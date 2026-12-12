"""Causal road-arm transition counting (Stage 10.4).

A stable exclusive ground anchor in arm A, followed by a stable exclusive
anchor in arm B and observed motion, is an engineering passage event, NOT an
AIC21 official ROI-exit event. No central-gap requirement, no GRU default.
Lengths are image-diagonal fractions, not world distances.
"""
from collections import Counter
import math
import cv2
import numpy as np
from core.scene_moi import CLASSES

ZONE_RULES = ("v1", "v2")


def validate_zone_rules(zone_rules: str) -> str:
    if not isinstance(zone_rules, str) or zone_rules not in ZONE_RULES:
        raise ValueError(f"Unsupported zone_rules {zone_rules!r}, expected one of {ZONE_RULES}")
    return zone_rules


class ZoneTransition:
    def __init__(self, topology, width, height, fps, zone_rules: str = "v1"):
        self.zone_rules = validate_zone_rules(zone_rules)
        self.fps=float(fps)
        self.scale=np.array([width,height],float)/math.hypot(width,height)
        self.arms={k:(np.asarray(v)*self.scale).astype(np.float32) for k,v in topology['arms'].items()}
        self.lookup=topology['lookup']
        self.centers={k:v.mean(axis=0) for k,v in self.arms.items()}
        self.junction=np.mean(list(self.centers.values()),axis=0)
        self.cfg=dict(dwell_seconds=.2, boundary_margin=.0015, max_gap_seconds=.4,
                      min_displacement=.025, min_destination_progress=.004,
                      min_direction_cosine=.25, min_outward_cosine=.15)
        self.cfg.update(topology.get('zone_settings',{}))
        self.dwell=max(3,math.ceil(self.cfg['dwell_seconds']*self.fps)+1)
        self.max_gap=max(1,math.ceil(self.cfg['max_gap_seconds']*self.fps))

    def membership(self, anchor):
        p=tuple(map(float,np.asarray(anchor)*self.scale))
        distances={k:cv2.pointPolygonTest(v,p,True) for k,v in self.arms.items()}
        hits=[k for k,d in distances.items() if d>=-self.cfg['boundary_margin']]
        if len(hits)!=1:return None
        k=hits[0]
        return k if distances[k]>=self.cfg['boundary_margin'] else None

    def step(self,state,samples,inside_seen):
        """Only past and present observations. State is per original Track ID.

        Store the first stable source and subsequent stable exclusive zones.
        Overlapping polygons and single-frame contacts do not assign a zone.
        Once a destination is supported, assess observed motion without waiting
        for the ROI boundary. Failures remain pending, never become straight.
        """
        idx=len(samples)-1;frame=int(samples[-1][0]); z=self.membership(samples[-1][7:9])
        last=state.get('last_frame');state['last_frame']=frame
        same_run = last is not None and z == state.get('run_zone')
        sequence = state.get('zone_sequence', ())
        # Only a pending destination can bridge one absent frame. An observed
        # change of membership always starts a fresh run, including None.
        bridge = (
            self.zone_rules == "v2" and same_run and frame - last == 2
            and len(sequence) == 1 and z is not None and z != sequence[0]
            and state['run_count'] < self.dwell and not state.get('run_bridged')
        )
        if same_run and (frame - last == 1 or bridge):
            state['run_count'] += 1
            if bridge:
                state['run_bridged'] = True
        else:
            state.update(run_zone=z,run_start=idx,run_count=1)
            if self.zone_rules == "v2":
                state.pop('run_bridged', None)
        if z is None or state['run_count']<self.dwell:return None
        seq=state.setdefault('zone_sequence',[])
        if not seq:
            seq.append(z);state['source_idx']=state['run_start'];state['last_source_idx']=idx
            state['status']='waiting_destination';return None
        if z!=seq[-1]:
            seq.append(z);state['destination_idx']=state['run_start'];state['last_attempt']=-10**9
        if len(seq)>2:
            state['status']='conflicting_zone_sequence';return None
        if len(seq)==1:
            state['last_source_idx']=idx;return None
        a,b=seq
        if (a,b) not in self.lookup:
            state['status']='unsupported_zone_pair';return None
        if not inside_seen:
            state['status']='waiting_roi_evidence';return None
        if frame-state.get('last_attempt',-10**9)<max(1,round(.2*self.fps)):return None
        state['last_attempt']=frame
        source=int(state['source_idx']);dest=int(state['destination_idx'])
        s=np.asarray(samples[source:],float);dest-=source
        diag,reason=self.motion(s,dest,a,b)
        state['status']=reason or 'zone_transition_confirmed';state['motion']=diag
        if reason:return None
        moi,move=self.lookup[(a,b)]
        votes=Counter()
        for v in s:votes[int(v[6])]+=float(v[5])
        cls=votes.most_common(1)[0][0]
        if cls not in (2,5,7):return None
        status='counted' if move in CLASSES else 'other_movement'
        return dict(status=status,moi_id=int(moi),movement=move,
                    vehicle_class='Truck' if cls==7 else 'Car',
                    match_method='ordered_exclusive_road_arms',completion='observed_zone_transition',
                    entry_arm=a,exit_arm=b,zone_sequence='>'.join(seq),
                    entry_zone_frame=int(s[0,0]),destination_zone_frame=int(s[dest,0]),
                    observations=len(samples),**diag)

    def _source_gap_recovered(self, s, left, dest, source):
        """Check one gap in the full window starting at the original source."""
        # The first dwell establishes the source. Recovery must finish before
        # the destination run starts, with no intervening misses or other arms.
        stop = left + 1 + self.dwell
        if left + 1 < self.dwell or stop > dest:
            return False
        recovery = s[left + 1:stop]
        return (
            np.all(np.diff(recovery[:, 0]) == 1)
            and all(self.membership(row[7:9]) == source for row in s[left:stop])
        )

    def motion(self,s,dest,a,b):
        if len(s)<2*self.dwell or dest<self.dwell or len(s)-dest<self.dwell:
            return {},'zone_insufficient_observations'
        if not np.isfinite(s).all():
            return {},'zone_temporal_gap'
        gaps = np.diff(s[:,0])
        if np.any(gaps <= 0):
            return {},'zone_temporal_gap'
        for left in np.flatnonzero(gaps > self.max_gap):
            if self.zone_rules == "v1" or not self._source_gap_recovered(s, left, dest, a):
                return {},'zone_temporal_gap'
        anchor=s[:,7:9]*self.scale
        center=(s[:,1:3]+s[:,3:5])/2*self.scale
        size=np.linalg.norm((s[:,3:5]-s[:,1:3])*self.scale,axis=1)
        jumps=np.linalg.norm(np.diff(center,axis=0),axis=1)
        limits=np.minimum(.10,np.maximum(.045,.8*np.maximum(size[:-1],size[1:])))*gaps
        if np.any(jumps>limits):return {},'zone_association_jump'
        k=min(3,self.dwell)
        src=np.median(anchor[:k],axis=0);end=np.median(anchor[-k:],axis=0)
        cs=np.median(center[:k],axis=0);ce=np.median(center[-k:],axis=0)
        delta=end-src;cd=ce-cs
        net=float(np.linalg.norm(delta));cn=float(np.linalg.norm(cd));med=float(np.median(size))
        axis=self.centers[b]-self.centers[a];axis/=max(float(np.linalg.norm(axis)),1e-9)
        direction=float(delta@axis/max(net,1e-9))
        agreement=float(delta@cd/max(net*cn,1e-9))
        # Count independent moving time windows, not accumulated detector jitter.
        # Use real timestamps (the source FPS can differ across videos).
        indices=np.unique(np.r_[0,np.searchsorted(s[:,0],np.arange(s[0,0]+max(1,round(.2*self.fps)),s[-1,0],max(1,round(.2*self.fps)))),len(s)-1]).astype(int)
        steps=np.linalg.norm(np.diff(center[indices],axis=0),axis=1)
        moving=int(np.sum(steps>=max(.002,.07*med)))
        # Destination movement is measured from the first stable contact to now.
        # A small net movement into a second blue polygon is not a completed route.
        v=anchor[-1]-anchor[dest];vc=center[-1]-center[dest]
        progress=float(np.linalg.norm(v));pc=float(np.linalg.norm(vc))
        outward=self.centers[b]-self.junction;outward/=max(float(np.linalg.norm(outward)),1e-9)
        cosine=float(v@outward/max(progress,1e-9))
        detail=dict(zone_net_displacement=round(net,6),zone_center_displacement=round(cn,6),
                    zone_moving_windows=moving,zone_direction_cosine=round(direction,6),
                    zone_destination_progress=round(progress,6),zone_outward_cosine=round(cosine,6))
        if net<max(self.cfg['min_displacement'],.30*med) or cn<max(.018,.22*med) or moving<2 or agreement<.55:
            return detail,'zone_motion_insufficient'
        if direction<self.cfg['min_direction_cosine']:return detail,'zone_direction_conflict'
        # Require observed displacement inside the destination and corroboration
        # by box center, rather than a single boundary touch or height jitter.
        if progress<max(self.cfg['min_destination_progress'],.065*float(np.median(size[dest:]))) or pc<.0025:
            return detail,'zone_waiting_destination_progress'
        if cosine<self.cfg['min_outward_cosine'] or float(v@vc/max(progress*pc,1e-9))<.50:
            return detail,'zone_destination_direction_conflict'
        return detail,None
