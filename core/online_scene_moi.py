"""Stage 10.6 causal adapter for the Stage 9 known-scene counter.
No GT, no camera filenames, no future observations. IDs scoped to one run.
"""
from collections import Counter, deque
import math
import cv2
import numpy as np
from core.scene_moi import count_tracks, overlap, overlay, CLASSES, COLORS

from core.verified_moi import resolve_verified, draw_topology
from core.turn_gate import resolve_turn_gate
from core.zone_transition import ZoneTransition, validate_zone_rules

FIELDS = ['frame_index','x1','y1','x2','y2','confidence','coco_class_id','anchor_x','anchor_y']


def validate_policy_zone_rules(policy: str, zone_rules: str) -> str:
    validate_zone_rules(zone_rules)
    if zone_rules != "v1" and policy != "zone_transition":
        raise ValueError(f"zone_rules={zone_rules!r} requires policy='zone_transition', got {policy!r}")
    return zone_rules


def _normalize_tracks(tracks):
    if tracks is None:
        return np.empty((0, 7), dtype=float)
    arr = np.asarray(tracks, dtype=float)
    if arr.size == 0:
        return np.empty((0, 7), dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 7:
        raise ValueError(f'Expected 2D tracks array with >=7 columns, got shape {arr.shape}')
    return arr


class OnlineSceneCounter:
    def __init__(self, roi, routes, width, height, fps, policy='strict', lost_grace=30,
                 topology=None, zone_rules: str = "v1"):
        self.zone_rules = validate_policy_zone_rules(policy, zone_rules)
        self.roi, self.routes = np.asarray(roi,np.float32), routes
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        if min(self.width,self.height,self.fps)<=0 or not math.isfinite(self.fps):
            raise ValueError('Invalid frame size/FPS')
        if policy not in ('strict','corridor','verified','turn_gate','zone_transition'): raise ValueError('Unknown match policy')
        self.policy=policy; self.topology=topology
        if policy=='zone_transition' and not (topology and topology.get('zone_transition_enabled')):
            raise ValueError('zone_transition requires a calibrated road topology for the recognized camera')
        self.zone_engine = self.aux_engine = None
        if policy == 'zone_transition':
            self.zone_engine = ZoneTransition(topology, width, height, fps, zone_rules=zone_rules)
            if topology.get('auxiliary'):
                self.aux_engine = ZoneTransition(
                    topology['auxiliary'], width, height, fps, zone_rules=zone_rules
                )
        self.grace=max(1,int(lost_grace),math.ceil(.5*self.fps))
        self.frames=0; self.finished=False
        self.pending={}; self.results={}; self.events=[]
        self.counts={c:{k:0 for k in ('Car','Truck')} for c in CLASSES}
        self.reopened=set(); self.tails={}; self.visible=[]
        self.review_paths={}
        self.post_zone_paths={}

    def _resolve(self, tid, frame, eof=False, completion=None, final=True, zone_result=None):
        state=self.pending[tid]; samples=state['samples']
        data=dict(metadata=dict(original_size=[self.width,self.height],fps=self.fps,processed_frames=frame+1),sample_fields=FIELDS,tracks=[dict(track_id=tid,samples=samples)])
        # On EOF there is not enough evidence that a missing track will never return.
        # Only explicitly observed exits have already been counted. Do not flush inferred exits.
        if zone_result is not None:
            valid_count=(zone_result.get('status')=='counted' and zone_result.get('movement') in CLASSES)
            result=dict(zone_result,track_id=tid,first_frame=samples[0][0],last_frame=samples[-1][0])
            if not valid_count and result.get('status')=='counted':
                result['status']='other_movement'
            result['zone_status']='zone_transition_confirmed'
            if valid_count:
                result.update(event_frame=int(frame),event_seconds=round(frame/self.fps,3))
                result.setdefault('event_scope','official_moi')
                self.events.append(result.copy());self.counts[result['movement']][result['vehicle_class']]+=1
                self.post_zone_paths[tid]=deque(maxlen=96)
        elif eof:
            result=dict(track_id=tid,first_frame=samples[0][0],last_frame=samples[-1][0],status='right_censored_at_end' if state['inside_seen'] else 'never_in_roi')
            if self.aux_engine is not None and state.get('aux_zone',{}).get('zone_sequence'):
                result['status']='right_censored_at_end'
            if self.policy in ('verified','turn_gate','zone_transition') and state.get('last_review') is not None:
                result['last_review_status']=state['last_review']['status']
        elif self.policy in ('verified','turn_gate','zone_transition'):
            resolver=resolve_turn_gate if self.policy=='turn_gate' else resolve_verified
            result=resolver(samples,self.roi,self.routes,self.width,self.height,self.fps,completion,self.topology)
            if self.zone_engine is not None:
                zone=state.get('zone',{});seq=zone.get('zone_sequence',[])
                # ROI fallback cannot contradict observed zone order or bypass a
                # rejected discontinuous/ambiguous passage. Never default straight.
                if result['status']=='counted':
                    incompatible=(len(seq)>2 or (seq and result.get('entry_arm')!=seq[0]) or
                        (len(seq)==2 and result.get('exit_arm')!=seq[1]))
                    blocked=zone.get('status') in ('zone_temporal_gap','zone_association_jump','zone_motion_insufficient',
                        'zone_direction_conflict','zone_destination_direction_conflict','conflicting_zone_sequence','unsupported_zone_pair')
                    if incompatible or blocked:
                        result=dict(result,status='zone_roi_conflict',previous_moi_id=result.get('moi_id'),moi_id=None,movement=None,vehicle_class=None)
                    else:
                        result['match_method']='zone_roi_fallback:'+result.get('match_method','verified')
                        result['zone_sequence']='>'.join(seq);result['zone_status']=zone.get('status','no_stable_zone')
            result.update(track_id=tid,first_frame=samples[0][0],last_frame=samples[-1][0])
            if not final and result['status'] not in ('counted','other_movement'):
                # A transient false exit must not permanently terminate a waiting car.
                # Retain the track, and retry only after further observations.
                state['last_review']=result;state['last_review_frame']=frame
                return
            if result['status']=='counted' and result.get('movement') in CLASSES:
                result.update(event_frame=int(frame),event_seconds=round(frame/self.fps,3),event_scope='official_moi')
                self.events.append(result.copy());self.counts[result['movement']][result['vehicle_class']]+=1
            elif result['status']=='counted':
                result['status']='other_movement'
        else:
            rows, events, _=count_tracks(data,self.roi,self.routes,policy=self.policy)
            result=rows[0]
            if events and result.get('status')=='counted' and result.get('movement') in CLASSES:
                result=dict(result)
                result['estimated_event_frame']=int(result['event_frame'])
                result['event_frame']=int(frame) # actual online confirmation time, never backdate
                result['event_seconds']=round(frame/self.fps,3)
                self.events.append(result.copy())
                self.counts[result['movement']][result['vehicle_class']]+=1
        if self.zone_engine is not None:
            z=state.get('aux_zone',{}) if result.get('event_scope')=='auxiliary' else state.get('zone',{});result.setdefault('zone_sequence','>'.join(z.get('zone_sequence',[])))
            result['zone_status']=z.get('status','no_stable_zone')
            for k,v in z.get('motion',{}).items():result.setdefault(k,v)
        if self.aux_engine is not None:
            az=state.get('aux_zone',{});result['aux_zone_sequence']='>'.join(az.get('zone_sequence',[]));result['aux_zone_status']=az.get('status','no_stable_zone')
        # Keep a bounded trace for reviewing real missed/incorrect turns. Preserve
        # dense endpoints, plus uniformly spaced historical observations.
        # Diagnostic only: never feeds back into the count decision.
        if self.policy in ('verified','turn_gate','zone_transition'):
            n=len(samples)
            indices=np.unique(np.r_[np.arange(min(n,12)),np.linspace(0,n-1,min(n,96),dtype=int),np.arange(max(0,n-12),n)]).tolist()
            self.review_paths[tid]=dict(track_id=tid,status=result['status'],observations=n,
                first_frame=int(samples[0][0]),last_frame=int(samples[-1][0]),
                samples=[samples[i] for i in indices],
                last_review=state.get('last_review'),zone_sequence=result.get('zone_sequence'),zone_status=result.get('zone_status'),aux_zone_sequence=result.get('aux_zone_sequence'),aux_zone_status=result.get('aux_zone_status'))
        self.pending.pop(tid)
        self.results[tid]=result

    def update(self, tracks, frame_shape):
        if self.finished:raise RuntimeError('Counter already finalized')
        h,w=frame_shape[:2]; frame=self.frames; seen=set(); self.visible=[]
        for row in _normalize_tracks(tracks):
            x1,y1,x2,y2,ident,conf,cls=row[:7]
            if not np.isfinite(row[:7]).all() or int(cls) not in (2,5,7):continue
            tid=int(ident)
            box=np.clip([x1/w,y1/h,x2/w,y2/h],0,1)
            if box[2]<=box[0] or box[3]<=box[1]:continue
            if tid in seen:raise ValueError('Duplicate Track ID in one frame')
            seen.add(tid)
            x1,y1,x2,y2=box; px=(x1+x2)/2;py=y2
            sample=[frame,*[round(float(v),6) for v in box],round(float(conf),5),int(cls),round(float(px),6),round(float(py),6)]
            tail=self.tails.setdefault(tid,deque(maxlen=20));tail.append((frame,px,py))
            self.visible.append((tid,box,float(conf),int(cls)))
            if tid in self.results:
                # Retain a bounded, sampled post-confirmation trace so early
                # labels can be audited; it never generates another count.
                if tid in self.post_zone_paths:
                    post=self.post_zone_paths[tid]
                    if not post or frame-post[-1][0]>=max(1,round(.2*self.fps)):
                        post.append(sample)
                # Observed exits may legitimately remain visible outside ROI. A return
                # after a disappearance-based resolution must never count a second time.
                if self.results[tid].get('completion') not in ('observed_roi_exit','observed_zone_transition'):self.reopened.add(tid)
                continue
            state=self.pending.setdefault(tid,dict(samples=[],inside_seen=False,last_flags=deque(maxlen=4 if self.policy in ('verified','turn_gate','zone_transition') else 3)))
            state['samples'].append(sample)
            inside=overlap(sample[1:5],self.roi)
            state['inside_seen'] |= inside
            if self.zone_engine is not None:
                result=self.zone_engine.step(state.setdefault('zone',{}),state['samples'],state['inside_seen'])
                if result is not None:
                    self._resolve(tid,frame,zone_result=result)
                    continue
            if self.aux_engine is not None:
                # Independent opposite-road event, requiring two stable observed
                # zones; official ROI does not define eligibility for this extension.
                az=state.setdefault('aux_zone',{})
                result=self.aux_engine.step(az,state['samples'],True)
                if result is not None:
                    result.update(event_scope='auxiliary',match_method='auxiliary_ordered_road_arms')
                    self._resolve(tid,frame,zone_result=result)
                    continue
            flags=state['last_flags'];flags.append((frame,inside))
            if self.policy in ('verified','turn_gate','zone_transition') and state['inside_seen'] and len(flags)>=3:
                last=list(flags)[-3:]
                if inside:
                    state.pop('last_review',None);state.pop('last_review_frame',None)
                aux_seq=state.get('aux_zone',{}).get('zone_sequence',[])
                aux_source=bool(self.aux_engine is not None and aux_seq and any(a==aux_seq[0] for a,b in self.aux_engine.lookup))
                if not aux_source and not any(f[1] for f in last) and last[1][0]==last[0][0]+1 and last[2][0]==last[1][0]+1 and frame-state.get('last_review_frame',-100000)>=max(1,round(.5*self.fps)):
                    self._resolve(tid,frame,completion='observed_roi_exit',final=False)
            elif self.policy not in ('verified','turn_gate','zone_transition') and len(flags)==3:
                (a,ia),(b,ib),(c,ic)=flags
                if ia and not ib and not ic and c==b+1 and b-a<=self.fps:
                    self._resolve(tid,frame)
        # After the tracker's lost-track buffer, count a credible edge exit only.
        for tid,state in list(self.pending.items()):
            if frame-state['samples'][-1][0]>=self.grace:
                completion='inferred_image_edge_exit'
                if self.policy in ('verified','turn_gate','zone_transition') and state.get('last_review') is not None:
                    last=list(state['last_flags'])[-3:]
                    if len(last)==3 and not any(f[1] for f in last) and last[1][0]==last[0][0]+1 and last[2][0]==last[1][0]+1:
                        completion='observed_roi_exit'
                self._resolve(tid,frame,completion=completion)
        for tid,tail in list(self.tails.items()):
            if frame-tail[-1][0]>=self.grace:self.tails.pop(tid)
        self.frames+=1
        return self.visible

    def finish(self):
        if self.finished:return
        for tid in list(self.pending):self._resolve(tid,max(0,self.frames-1),eof=True)
        self.finished=True

    def review_data(self):
        """Bounded per-track diagnostic paths; not a replacement for raw tracks."""
        records=[dict(v,post_count_samples=list(self.post_zone_paths[tid])) if tid in self.post_zone_paths else v for tid,v in self.review_paths.items()]
        return dict(schema_version=1,fields=FIELDS,frame_size=[self.width,self.height],
                    fps=self.fps,frames=self.frames,coordinate_system='normalized xyxy and bottom-center, zero-based frame',
                    sampling='all if <=96; otherwise up to 96 uniformly spaced observations + first/last 12',
                    tracks=records)

    def diagnostics(self):
        status=Counter(r['status'] for r in self.results.values())
        if self.pending:status['pending']=len(self.pending)
        checkpoint_counts={k:sum(e['movement']==k and e.get('completion')=='observed_turn_checkpoint' for e in self.events) for k in CLASSES}
        zone_counts={k:sum(e['movement']==k and e.get('completion')=='observed_zone_transition' for e in self.events) for k in CLASSES}
        official=[e for e in self.events if e.get('event_scope')!='auxiliary'];aux=[e for e in self.events if e.get('event_scope')=='auxiliary']
        by_class=lambda events:{k:{v:sum(e['movement']==k and e['vehicle_class']==v for e in events) for v in ('Car','Truck')} for k in CLASSES}
        return dict(frames=self.frames,counts=self.counts,total=len(self.events),official_moi_total=len(official),auxiliary_total=len(aux),official_moi_counts_by_class=by_class(official),auxiliary_counts=by_class(aux),auxiliary_route_counts=dict(Counter(str(e['moi_id']) for e in aux)),checkpoint_counts=checkpoint_counts,zone_transition_counts=zone_counts,roi_exit_or_edge_total=len(self.events)-sum(checkpoint_counts.values())-sum(zone_counts.values()),status=dict(status),completion_types=dict(Counter(r['completion'] for r in self.events)),moi_counts=dict(Counter(str(r['moi_id']) for r in official)),reappeared_after_resolution=len(self.reopened),lost_grace_frames=self.grace,topology_mode='road_arms_zone_transition' if self.zone_engine is not None else ('road_arms_turn_checkpoint' if self.topology and self.topology.get('turn_gate_enabled') and self.policy=='turn_gate' else 'road_arms' if self.topology else 'guarded_route') if self.policy in ('verified','turn_gate','zone_transition') else 'legacy')

    def rows(self):
        return list(self.results.values())+[dict(track_id=tid,first_frame=s['samples'][0][0],last_frame=s['samples'][-1][0],status='pending',last_review_status=s.get('last_review',{}).get('status'),zone_sequence='>'.join(s.get('zone',{}).get('zone_sequence',[])),zone_status=s.get('zone',{}).get('status')) for tid,s in self.pending.items()]

    def annotate(self, image, show_routes=True):
        im=overlay(image,self.roi,self.routes if show_routes else []);
        if self.policy in ('verified','turn_gate','zone_transition') and show_routes:im=draw_topology(im,self.topology)
        h,w=im.shape[:2];d=np.array([w,h])
        for tid,box,conf,cls in self.visible:
            a,b=np.rint(box.reshape(2,2)*d).astype(int)
            r=self.results.get(tid,{}); confirmed=r.get('status')=='counted' and r.get('movement') in COLORS;col=COLORS[r['movement']] if confirmed else (225,225,225)
            cv2.rectangle(im,tuple(a),tuple(b),col,2)
            tag=f'#{tid}'+(f" {r['movement'].upper()} "+(f"AUX{r['moi_id']}" if r.get('event_scope')=='auxiliary' else f"M{r['moi_id']}") if confirmed else (' ?' if tid not in self.results else ' UNCOUNTED'))
            if self.zone_engine is not None and not confirmed and tid in self.pending:
                seq=self.pending[tid].get('zone',{}).get('zone_sequence',[])
                if seq:tag+=' '+'>'.join(seq)
                az=self.pending[tid].get('aux_zone',{}).get('zone_sequence',[])
                if az:tag+=' '+'>'.join(az)
            cv2.putText(im,tag,(a[0],max(14,a[1]-5)),0,.45,col,1,cv2.LINE_AA)
            tail=np.array([[x,y] for _,x,y in self.tails.get(tid,[])])*d
            if len(tail)>1:
                cv2.polylines(im,[np.rint(tail).astype(np.int32)],False,col,1,cv2.LINE_AA)
                p=tail[-1];v=p-tail[-min(5,len(tail))];n=np.linalg.norm(v)
                # Stationary/low-motion boxes remain visible; suppress their jitter arrows.
                threshold=max(3.,.003*math.hypot(w,h),.08*np.linalg.norm(b-a)) if self.policy in ('verified','turn_gate','zone_transition') else 2.
                if n>=threshold:
                    # Arrow follows observed screen motion, not a guessed turn label.
                    start=tuple(np.rint(p).astype(int));end=tuple(np.rint(p+v/n*max(18,round(w*.025))).astype(int))
                    cv2.arrowedLine(im,start,end,(20,20,20),5,cv2.LINE_AA,tipLength=.35)
                    cv2.arrowedLine(im,start,end,col,3,cv2.LINE_AA,tipLength=.35)
        return im
