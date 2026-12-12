"""AIC21 cam_10 MOI counter. Official ROI; explicitly heuristic movement/exit inference.
Keep detection/tracking separate from event counting. No ground truth used at inference.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import inspect
import json
import cv2
import numpy as np


@dataclass(frozen=True)
class Movement:
    id: int
    name: str
    english: str
    image_arrow: tuple
    official_name: str


def load_moi_config(path):
    config = json.loads(
    Path(path).read_text(encoding="utf-8").removeprefix("\ufeff")
    )   
    if config.get('schema') != 'aic21_single_approach_moi_v2' or config.get('camera') != 'cam_10':
        raise ValueError('This MOI adapter is calibrated for AIC21 cam_10 only')
    w,h = config['source_size']
    if min(w,h)<=0: raise ValueError('Invalid source size')
    roi=np.asarray(config['roi_pixels'],dtype=np.float32)
    if roi.ndim!=2 or roi.shape[1]!=2 or len(roi)<3 or not np.isfinite(roi).all() or (roi<0).any() or (roi>[w,h]).any() or not cv2.isContourConvex(roi):
        raise ValueError('Expected a valid convex ROI in source pixel coordinates')
    for key,n in [('approach_polygon',None),('stop_gate',2)]:
        p=np.asarray(config[key],dtype=float)
        if p.ndim!=2 or p.shape[1]!=2 or (len(p)!=n if n else len(p)<3) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
            raise ValueError(f'Invalid normalized {key}')
    a,b=np.asarray(config['stop_gate'],float)
    if np.linalg.norm(b-a)<1e-6: raise ValueError('Zero-length gate')
    cuts=config['gate_lane_breaks']
    if len(cuts)!=2 or not 0<cuts[0]<cuts[1]<1: raise ValueError('Invalid gate fractions')
    if sorted(m['id'] for m in config['movements'])!=[1,2,3]: raise ValueError('Expected MOI IDs 1,2,3')
    if not 0<float(config['exit_margin'])<.15 or int(config['lost_confirm_frames'])<1: raise ValueError('Invalid exit settings')
    if set(config['class_map'].values())!={'Car','Truck'}: raise ValueError('Expected Car/Truck class map')
    expected={1:('画面左转','右转',[-1,0]),2:('下行直行','直行',[0,1]),3:('画面右转','左转',[1,0])}
    for m in config['movements']:
        if (m['name'],m['official_name'],m['image_arrow']) != expected[m['id']]:
            raise ValueError('Display names and arrows must preserve official MOI ID mapping')
    up=config['supplemental_upward']
    for key in ('entry_gate','count_gate'):
        a=np.asarray(up[key],dtype=float)
        if a.shape!=(2,2) or not np.isfinite(a).all() or (a<0).any() or (a>1).any() or a[0,0]>=a[1,0] or abs(a[0,1]-a[1,1])>1e-8:
            raise ValueError('Supplemental gates must be horizontal, normalized, left-to-right segments')
    if up['entry_gate'][0][1]<=up['count_gate'][0][1] or float(up['max_transit_seconds'])<=0:
        raise ValueError('Supplemental upper gate must be above the entry gate')
    if up['name'] in [m['name'] for m in config['movements']]: raise ValueError('Duplicate display name')
    return config


def crosses_upward(prev,p,gate):
    """Return true only for upward intersection with the finite horizontal segment."""
    a,b=gate
    y=float(a[1]); y0,y1=float(prev[1]),float(p[1])
    if not y1<y<=y0:return False
    x=float(prev[0]+(p[0]-prev[0])*(y-y0)/(y1-y0))
    return float(a[0])<=x<float(b[0])


class MovementCounter:
    """One event per track. Gate provides a lane prior, boundary motion checks route.
    Full ROI exit when observed; near-border disappearance is a separately labelled proxy.
    Never count a stopped/occluded central track, or flush incomplete tracks at EOF.
    """
    def __init__(self, config, fps=10):
        self.config=config
        self.fps=float(fps)
        if self.fps<=0: raise ValueError('Invalid FPS')
        self.lanes=[Movement(m['id'],m['name'],m['english'],tuple(m['image_arrow']),m['official_name']) for m in config['movements']]  # app compatibility only
        self.by_id={m.id:m for m in self.lanes}
        self.counts={m.name:{'Car':0,'Truck':0} for m in self.lanes}
        self.events=[];self.states={};self.counted_ids=set();self.trajectories=defaultdict(lambda:deque(maxlen=35))
        self.class_map={int(k):v for k,v in config['class_map'].items()}
        self.roi=np.asarray(config['roi_pixels'],np.float32)/np.asarray(config['source_size'],np.float32)
        self.roi=self.roi.astype(np.float32)
        self.approach=np.asarray(config['approach_polygon'],np.float32)
        self.a,self.b=np.asarray(config['stop_gate'],float);self.v=self.b-self.a
        self.cuts=config['gate_lane_breaks']
        self.margin=float(config['exit_margin']);self.confirm=max(1,int(config['lost_confirm_frames']))
        self.max_gap=max(self.confirm+1,round(self.fps*2))
        self.active_ids=set()
        self.diagnostics=Counter()
        up=config['supplemental_upward']
        self.up_name=up['name']
        self.up_entry=np.asarray(up['entry_gate'],float)
        self.up_gate=np.asarray(up['count_gate'],float)
        self.up_max_frames=max(1,round(self.fps*float(up['max_transit_seconds'])))
        self.up_counts={'Car':0,'Truck':0}
        self.up_events=[]
        self.up_counted_ids=set()

    def _side(self,p):
        d=p-self.a
        return float(self.v[0]*d[1]-self.v[1]*d[0])

    def _overlaps(self,box):
        x1,y1,x2,y2=box
        if x2<=x1 or y2<=y1:return False
        rect=np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],np.float32)
        area,_=cv2.intersectConvexConvex(self.roi,rect)
        return area>1e-8

    def _candidate(self,s,edge,point):
        """Resolve approach-lane prior and observed exit edge; reject ambiguous routes.
        For this camera the through lane on image-left can exit at the lower-left corner.
        A turn is not declared from arbitrary cross traffic or from stop-line crossing alone.
        """
        prior=s['prior']
        if not prior or edge=='top':return None
        x,y=point
        if prior==1 and edge=='left' and y>=.53:return 1
        if prior==3 and edge=='right' and y>=.53:return 3
        if prior==2 and (edge=='bottom' or (edge=='left' and y>=.76)):return 2
        # Through traffic can legitimately leave through bottom near either corner.
        # Do not coerce inconsistent gate/exit observations into an official MOI.
        return None

    def _exit_edge(self,s):
        """Use recent observed displacement and bbox proximity to ROI boundary.
        Near-boundary loss is a proxy, never generic lost-track counting.
        """
        if len(s['recent'])<2:return None
        p=np.asarray(s['recent'][-1]); centers=s['centers']; dx,dy=np.asarray(centers[-1])-np.asarray(centers[0])
        x1,y1,x2,y2=s['box']; m=self.margin
        cx,cy=centers[-1]; bw,bh=x2-x1,y2-y1
        # A box touching a boundary is insufficient: the observed center must also be close.
        # Use a stricter center band for disappearance than box proximity alone.
        # Top edge is tilted; interpolate y on official polygon's first edge.
        r0,r1=self.roi[:2]; top=float(r0[1]+(r1[1]-r0[1])*np.clip((p[0]-r0[0])/(r1[0]-r0[0]),0,1))
        if y1<=top+m and dy<-.012 and abs(dy)>=abs(dx)*.6:return 'top'
        options=[]
        if x1<=float(self.roi[:,0].min())+m and cx<=max(.10,bw*.6) and dx<-.012:options.append(('left',abs(dx)))
        if x2>=float(self.roi[:,0].max())-m and cx>=1-max(.10,bw*.6) and dx>.012:options.append(('right',abs(dx)))
        if y2>=float(self.roi[:,1].max())-m and cy>=1-max(.12,bh*.6) and dy>.012:options.append(('bottom',abs(dy)))
        if not options:return None
        # Direction in normalized image coordinates; near corner prefer larger displacement.
        return max(options,key=lambda item:item[1])[0]

    def _emit(self,tid,s,frame,kind):
        if tid in self.counted_ids or not s['eligible'] or s.get('finished'):return
        edge=self._exit_edge(s)
        mid=self._candidate(s,edge,s['recent'][-1]) if edge else None
        if mid is None:
            if kind=='inferred_border_exit':
                self.diagnostics['unresolved_exit']+=1
                s['finished']=True
            return
        movement=self.by_id[mid];vehicle=s['classes'].most_common(1)[0][0]
        self.counted_ids.add(tid);s['finished']=True
        self.counts[movement.name][vehicle]+=1
        event_frame=int(frame) if kind=='observed_roi_exit' else int(s['last'])+1
        self.events.append(dict(frame=event_frame,frame_id=event_frame+1,timestamp_s=round(event_frame/self.fps,3),confirmed_frame=int(frame),track_id=int(tid),lane=movement.name,direction=movement.name,movement_id=mid,official_movement=movement.official_name,vehicle_class_id=1 if vehicle=='Car' else 2,vehicle=vehicle,confidence=float(s['confidence']),exit_kind=kind,exit_edge=edge,last_seen_frame=int(s['last'])))
        self.diagnostics[kind]+=1

    def update(self,tracks,frame_index,frame_shape,timestamp=0.0):
        h,w=frame_shape[:2]
        sw,sh=self.config['source_size']
        if abs((w/h)/(sw/sh)-1)>.01:raise ValueError('Video aspect ratio differs from cam_10 calibration; no crop/rotation allowed')
        self.active_ids=set()
        for row in tracks:
            x1,y1,x2,y2,tid,conf,cls=row[:7];tid=int(tid);cls=int(cls)
            if cls not in self.class_map:continue
            self.active_ids.add(tid)
            box=np.asarray([x1/w,y1/h,x2/w,y2/h],float)
            p=np.array([(box[0]+box[2])/2,box[3]],float) # bottom center, approximate ground contact
            state=self.states.get(tid)
            if state is None or frame_index-state['last']>self.max_gap:
                state={'last':frame_index,'eligible':False,'seen_approach':False,'prior':None,'prev':None,'recent':deque(maxlen=max(4,round(self.fps*.7))),'centers':deque(maxlen=max(4,round(self.fps*.7))),'classes':Counter(),'finished':False,'box':box,'confidence':float(conf),'lost_checked':False,'up_entry_frame':None}
                self.states[tid]=state
            s=state;gap=frame_index-s['last'];prev=s['prev'] if gap<=max(1,round(self.fps*.4)) else None
            if gap>max(1,round(self.fps*.4)):
                s['recent'].clear();s['centers'].clear();s['up_entry_frame']=None
            s['last']=frame_index;s['box']=box;s['confidence']=float(conf);s['lost_checked']=False
            s['recent'].append(tuple(p));s['centers'].append(((box[0]+box[2])/2,(box[1]+box[3])/2));s['classes'][self.class_map[cls]]+=1
            self.trajectories[tid].append((int(p[0]*w),int(p[1]*h)))
            overlap=self._overlaps(box)
            s['eligible']|=overlap
            if overlap and cv2.pointPolygonTest(self.approach,tuple(map(float,p)),False)>=0 and self._side(p)<=0:
                s['seen_approach']=True
            if prev is not None and s['seen_approach'] and not s['finished'] and not s['prior']:
                d0,d1=self._side(prev),self._side(p)
                # Only approach -> intersection (image downward) crossing.
                if d0<=0<d1 and p[1]-prev[1]>.001:
                    q=prev+(p-prev)*(d0/(d0-d1));along=float(np.dot(q-self.a,self.v)/np.dot(self.v,self.v))
                    if 0<=along<=1:
                        s['prior']=1 if along<self.cuts[0] else (2 if along<self.cuts[1] else 3)
            if s['eligible'] and not overlap and s['prior'] and not s['finished']:
                self._emit(tid,s,frame_index,'observed_roi_exit')
            # Independent reverse-carriageway passage counter. Never write into official MOI events.
            if tid not in self.up_counted_ids:
                if s['up_entry_frame'] is not None and frame_index-s['up_entry_frame']>self.up_max_frames:
                    s['up_entry_frame']=None
                if prev is not None and crosses_upward(prev,p,self.up_entry):
                    s['up_entry_frame']=frame_index
                # Reset if a track goes back below the entry gate before completing its passage.
                if s['up_entry_frame'] is not None and p[1]>self.up_entry[0,1]+.025:
                    s['up_entry_frame']=None
                if prev is not None and s['up_entry_frame'] is not None and crosses_upward(prev,p,self.up_gate):
                    vehicle=s['classes'].most_common(1)[0][0]
                    self.up_counted_ids.add(tid);self.up_counts[vehicle]+=1
                    self.up_events.append(dict(frame=int(frame_index),frame_id=int(frame_index)+1,timestamp_s=round(frame_index/self.fps,3),track_id=tid,direction=self.up_name,vehicle=vehicle,vehicle_class_id=1 if vehicle=='Car' else 2,entry_frame=int(s['up_entry_frame']),confidence=float(conf),protocol='supplemental_two_gate_upward'))
            s['prev']=p
        for tid,s in list(self.states.items()):
            gap=frame_index-s['last']
            if gap>=self.confirm and not s['lost_checked'] and not s['finished']:
                s['lost_checked']=True
                if s['eligible'] and s['prior'] and self._exit_edge(s):
                    self._emit(tid,s,frame_index,'inferred_border_exit')
            if gap>self.max_gap:
                if s['prior'] and not s['finished'] and tid not in self.counted_ids:self.diagnostics['lost_without_exit']+=1
                self.states.pop(tid);self.trajectories.pop(tid,None)
        return self.counts

    def rows(self):
        return [{'车道':m.name,'车型':v,'累计流量':n} for m in self.lanes for v,n in self.counts[m.name].items()]

    def official_rows(self):
        return [{'movement_id':m.id,'official_movement':m.official_name,'display_direction':m.name,'vehicle_class_id':1 if v=='Car' else 2,'vehicle':v,'count':n} for m in self.lanes for v,n in self.counts[m.name].items()]

    def display_counts(self):
        return {**self.counts,self.up_name:self.up_counts}

    def display_rows(self):
        return self.rows()+[{'车道':self.up_name,'车型':v,'累计流量':n} for v,n in self.up_counts.items()]

    def supplemental_report(self):
        return {'protocol':'supplemental_two_gate_upward','direction':self.up_name,'counts':dict(self.up_counts),'total':len(self.up_events),'events':list(self.up_events),'not_official_moi':True}

    def status(self):
        return dict(self.diagnostics, pending=sum(bool(s['prior']) and not s['finished'] and tid not in self.counted_ids for tid,s in self.states.items()), supplemental_upward=len(self.up_events))


COLORS={1:(80,210,255),2:(90,220,130),3:(235,150,100)}
UP_COLOR=(235,105,220)


def _panel(image,counter):
    h,w=image.shape[:2];px,py=12,12;pw=min(345,w-24);ph=min(146,h-24)
    area=image[py:py+ph,px:px+pw]
    if area.size==0:return image
    area[:]=cv2.addWeighted(area,.12,np.full_like(area,(16,24,35)),.88,0)
    cv2.putText(image,'CAM 10 | MOI + separate UP',(22,32),0,.52,(245,245,245),1,cv2.LINE_AA)
    for i,m in enumerate(counter.lanes):
        c=counter.counts[m.name]
        cv2.putText(image,f'M{m.id} {m.english}: {sum(c.values())} C:{c["Car"]} T:{c["Truck"]}',(22,56+23*i),0,.43,COLORS[m.id],1,cv2.LINE_AA)
    c=counter.up_counts
    cv2.putText(image,f'UP (aux): {sum(c.values())} C:{c["Car"]} T:{c["Truck"]}',(22,125),0,.48,UP_COLOR,1,cv2.LINE_AA)
    return image


def draw_geometry(frame,counter,show_panel=True):
    image=frame.copy();h,w=image.shape[:2];scale=np.asarray([w,h]);roi=np.rint(counter.roi*scale).astype(np.int32)
    cv2.polylines(image,[roi],True,(70,220,250),2,cv2.LINE_AA)
    approach=np.rint(counter.approach*scale).astype(np.int32);cv2.polylines(image,[approach],True,(200,200,200),1,cv2.LINE_AA)
    breaks=[0,*counter.cuts,1]
    for mid,(lo,hi) in enumerate(zip(breaks,breaks[1:]),1):
        a=np.rint((counter.a+lo*counter.v)*scale).astype(int);b=np.rint((counter.a+hi*counter.v)*scale).astype(int)
        cv2.line(image,tuple(a),tuple(b),COLORS[mid],3,cv2.LINE_AA)
        center=(a+b)//2;cv2.putText(image,f'M{mid}',(int(center[0])-12,int(center[1])-9),0,.55,COLORS[mid],2,cv2.LINE_AA)
    # Draw separate opposing-carriageway gates. Lower = entry, upper = count.
    for gate,label in ((counter.up_entry,'UP entry'),(counter.up_gate,'UP count')):
        a,b=np.rint(gate*scale).astype(int)
        cv2.line(image,tuple(a),tuple(b),UP_COLOR,3,cv2.LINE_AA)
        cv2.putText(image,label,(int(a[0])+3,max(16,int(a[1])-7)),0,.47,UP_COLOR,1,cv2.LINE_AA)
    if show_panel:_panel(image,counter)
    return image


class MovementTracker:
    """Drop-in dashboard tracker interface; preserves original detector and ByteTrack."""
    def __init__(self, fps, config, tracker_preset="baseline", tracker_overrides=None):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from configs import get_tracker_config
        tcfg = get_tracker_config(tracker_preset, tracker_overrides)
        self.tracker_config = tcfg
        self.det_conf = (
            tcfg["det_conf"]
            if (tracker_overrides and "det_conf" in tracker_overrides)
            else min(tcfg["det_conf"], tcfg["track_low_thresh"])
        )
        args = SimpleNamespace(
            track_high_thresh=tcfg["track_high_thresh"],
            track_low_thresh=tcfg["track_low_thresh"],
            new_track_thresh=tcfg["new_track_thresh"],
            track_buffer=tcfg["track_buffer"],
            match_thresh=tcfg["match_thresh"],
            fuse_score=tcfg["fuse_score"],
        )
        kwargs = {'frame_rate': max(1, round(fps))} if 'frame_rate' in inspect.signature(BYTETracker).parameters else {}
        self.tracker = BYTETracker(args, **kwargs)
        self.counter = MovementCounter(config, fps); self.frame_index = 0; self.fps = fps

    def update(self,detections,frame):
        from ultralytics.engine.results import Boxes
        boxes=Boxes(np.asarray(detections,dtype=np.float32).reshape(-1,6),frame.shape[:2])
        tracks=self.tracker.update(boxes,frame)
        self.counter.update(tracks,self.frame_index,frame.shape,self.frame_index/self.fps);self.frame_index+=1
        return tracks

    def annotate(self,frame,tracks):
        image=draw_geometry(frame,self.counter,False);h,w=image.shape[:2]
        for row in tracks:
            x1,y1,x2,y2,tid,conf,cls=row[:7];tid=int(tid);cls=int(cls)
            if cls not in self.counter.class_map:continue
            s=self.counter.states.get(tid,{})
            mid=s.get('prior');up_done=tid in self.counter.up_counted_ids;up_pending=s.get('up_entry_frame') is not None
            is_up=up_done or up_pending
            color=UP_COLOR if is_up else COLORS.get(mid,(60,235,140))
            cv2.rectangle(image,(int(x1),int(y1)),(int(x2),int(y2)),color,2)
            tag=f'#{tid} {self.counter.class_map[cls]}'
            if is_up:tag+=' UP' if up_done else ' UP?'
            elif mid and not s.get('finished'):tag+=f' M{mid}?'
            cv2.putText(image,tag,(max(0,int(x1)),max(14,int(y1)-5)),0,.46,color,1,cv2.LINE_AA)
            points=np.asarray(self.counter.trajectories.get(tid,[]),np.int32)
            if len(points)>1:cv2.polylines(image,[points],False,color,2,cv2.LINE_AA)
            # Arrow is a moving provisional MOI cue, not a confirmed count.
            if is_up or (mid and not s.get('finished')):
                center=np.asarray([(x1+x2)/2,(y1+y2)/2]);u=np.asarray([0,-1] if is_up else self.counter.by_id[mid].image_arrow)
                size=max(12,min(30,int(min(x2-x1,y2-y1)*.4)))
                a=np.rint(center-u*size).astype(int);b=np.rint(center+u*size).astype(int)
                cv2.arrowedLine(image,tuple(a),tuple(b),(20,20,20),5,cv2.LINE_AA,tipLength=.35)
                cv2.arrowedLine(image,tuple(a),tuple(b),color,3,cv2.LINE_AA,tipLength=.35)
        return _panel(image,self.counter)
