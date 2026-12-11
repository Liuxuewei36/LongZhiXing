"""Optional passage-checkpoint protocol for cam_6, not official ROI scoring.
No inferred class from absent motion evidence. Gate geometry is transcribed from
Stage 9's directed official arrows. Never uses future frames or GRU fallback.
"""
from collections import Counter
import math
import numpy as np
from core.scene_moi import CLASSES, overlap
from core.verified_moi import resolve_verified, motion_evidence, arm_at, unit

# All lengths in image-diagonal units, not meters or physical speeds.
FRACTIONS=(.14,.50,.85)
HALF_WIDTH=.024
MIN_POST_PROGRESS=.012


def directed_gate_passage(p, frames, reference, fps, width=HALF_WIDTH):
    """Three finite, directed gates, crossed in time order by observed samples.
    Gate intersections may be interpolated only across short observed gaps.
    """
    p=np.asarray(p,float); f=np.asarray(frames,float); q=np.asarray(reference,float)
    if len(p)<8 or len(q)<8 or len(f)!=len(p):return None
    if not np.isfinite(p).all() or not np.isfinite(q).all() or np.any(np.diff(f)<=0):return None
    L=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum())
    if L<.035:return None
    hits=[];prev=-1
    for frac in FRACTIONS:
        k=round(frac*(len(q)-1)); a=q[k];v=unit(q[min(k+2,len(q)-1)]-q[max(0,k-2)])
        along=(p-a)@v
        found=None
        for i in np.flatnonzero((along[:-1]<0)&(along[1:]>=0)):
            if i<=prev or f[i+1]-f[i]>max(1,math.ceil(.4*fps)):continue
            delta=p[i+1]-p[i]
            if np.linalg.norm(delta)<1e-6 or float(unit(delta)@v)<.4:continue
            alpha=float(-along[i]/(along[i+1]-along[i])); cross=p[i]+alpha*delta
            lateral=float(np.linalg.norm(cross-a))
            if lateral>width:continue
            found=(int(i),float(f[i]+alpha*(f[i+1]-f[i])),cross,lateral,v);break
        if found is None:return None
        prev=found[0];hits.append(found)
    i,frame,cross,lateral,v=hits[-1]
    # Require observed motion beyond the final gate, not a last-sample touch.
    if len(p)-i-1<3 or f[-1]-frame<.15*fps:return None
    # Terminal course must be consistent with the outgoing arrow. No fixed angle
    # between the *initial and final* headings is used to define a turn.
    post=p[i+1:]; progress=float((p[-1]-cross)@v)
    if progress<MIN_POST_PROGRESS or float(unit(p[-1]-p[max(i+1,len(p)-max(3,round(.6*fps)))])@v)<.55:return None
    if float(np.min((post-cross)@v))<-.006:return None
    # Guard against a large deviation after matching a short arrow prefix.
    off=p[-1]-cross; lateral_end=float(np.linalg.norm(off-(off@v)*v))
    if lateral_end>max(.045,.60*float(np.linalg.norm(off))):return None
    return dict(gate_frames=[round(h[1],3) for h in hits],
                gate_max_lateral=round(max(h[3] for h in hits),6),
                gate_post_progress=round(progress,6))


def gate_candidates(s, evidence, topology, routes, fps):
    """All directed routes compete, including straight and other movements."""
    p=evidence['anchor']; scale=evidence['scale']; xy=p/scale
    k=max(3,min(len(p)//4,round(.5*fps)))
    entry=arm_at(xy[:k],topology['arms']); exit_=arm_at(xy[-k:],topology['arms'])
    route_arms={int(i):(a,b,c) for (a,b),(i,c) in topology['lookup'].items()}
    good=[]
    for r in routes:
        moi=int(r['moi_id']); pair=route_arms.get(moi)
        if not pair:continue
        a,b,move=pair
        if entry is not None and a!=entry:continue
        hit=directed_gate_passage(p,s[:,0],r['path'],fps)
        if hit is not None:good.append(dict(moi_id=moi,movement=move,entry=a,exit=b,**hit))
    return good,entry,exit_


def resolve_turn_gate(samples,roi,routes,w,h,fps,completion,topology=None):
    """Keep old verified behavior except optional, explicit checkpoint events.
    - Competing turn evidence may veto straight; it never silently relabels it.
    - Recover only uniquely observed turns with a known entry, and consistent
      exit evidence. Interior disappearance is allowed only under this alternate
      event definition, after all directed gates were actually crossed.
    - All previous stationary/association-jump checks remain mandatory.
    """
    base=resolve_verified(samples,roi,routes,w,h,fps,completion,topology)
    if not topology or not topology.get('turn_gate_enabled'):return base
    s=np.asarray(samples,float)
    if len(s)<12 or not np.isfinite(s).all() or np.any(np.diff(s[:,0])<=0) or np.diff(s[:,0]).max()>fps:return base
    if base['status'] not in ('counted','lost_or_not_completed','unknown_entry_or_exit_arm','missing_intersection_traversal','corner_route_unconfirmed'):return base
    if not any(overlap(b,roi) for b in s[:,1:5]):return base
    ev,reason,diag=motion_evidence(s,w,h,fps)
    if ev is None:return base
    cand,entry,exit_=gate_candidates(s,ev,topology,routes,fps)
    ids=','.join(str(c['moi_id']) for c in cand)
    base=dict(base,gate_candidate_mois=ids,gate_entry_arm=entry,gate_exit_arm=exit_)
    # Existing straight count must not override strong contradictory turn evidence.
    # Use ambiguity rather than claim the alternative is correct without GT.
    if base['status']=='counted':
        if base['movement']=='straight' and any(c['movement'] in ('left','right') for c in cand):
            return dict(base,status='turn_vs_straight_ambiguous',previous_moi_id=base['moi_id'],previous_movement=base['movement'],moi_id=None,movement=None,vehicle_class=None)
        return base
    if len(cand)!=1:return base
    c=cand[0]
    if c['movement'] not in ('left','right') or entry!=c['entry']:return base
    if exit_ is not None and exit_!=c['exit']:return dict(base,status='gate_exit_conflict')
    # Do not allow travel through an unrelated arm or return to the entry arm.
    xy=ev['anchor']/ev['scale']
    import cv2
    for name,poly in topology['arms'].items():
        if name not in (c['entry'],c['exit']):
            if sum(cv2.pointPolygonTest(poly,tuple(map(float,x)),False)>=0 for x in xy)>=max(3,round(.5*fps)):
                return dict(base,status='gate_other_arm_conflict')
    if exit_==entry:return dict(base,status='gate_exit_conflict')
    # If a confirmed geometric exit exists, retain the original exit definition.
    # Otherwise explicitly record passage, NOT a verified ROI exit.
    exit_type=base.get('completion','observed_turn_checkpoint')
    # A short loss inside the image may represent an occlusion. In this mode only
    # the already observed completed checkpoint is counted, not an invented exit.
    if base['status']=='lost_or_not_completed':exit_type='observed_turn_checkpoint'
    vote=Counter()
    for v in s:vote[int(v[6])]+=float(v[5])
    cls=vote.most_common(1)[0][0]
    if cls not in (2,5,7):return dict(base,status='excluded_class')
    return dict(base,**{k:v for k,v in c.items() if k not in ('entry','exit')},status='counted',vehicle_class='Truck' if cls==7 else 'Car',match_method='verified_turn_checkpoint',completion=exit_type,entry_arm=entry,exit_arm=exit_,gate_last_observed_frame=int(s[-1,0]))
