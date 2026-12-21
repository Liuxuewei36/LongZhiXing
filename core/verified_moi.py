"""Conservative motion/exit verification for Stage 10. No GT or future frames.
Cam 6 uses road-arm topology digitized from the official diagram. Other cameras
use a conservative route matcher; no claim of validated topology there.
"""
import json
from pathlib import Path
from collections import Counter
import math
import cv2
import numpy as np
from core.scene_moi import transform, overlap, corridor_score, CLASSES, COLORS
from core.zone_transition import ZoneTransition
from utils.match_aic21_moi import resample

TOPOLOGY_VARIANTS = ('v1', 'v2')


def _segments_intersect(a1, a2, b1, b2, eps=1e-9):
    """Return True if 2D closed line segments [a1, a2] and [b1, b2] intersect or touch."""
    def cross(u, v):
        return float(u[0] * v[1] - u[1] * v[0])

    def on_seg(p, q, r):
        return (
            min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
            and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps
        )

    p1, p2 = np.asarray(a1, float), np.asarray(a2, float)
    q1, q2 = np.asarray(b1, float), np.asarray(b2, float)
    d1 = cross(q2 - q1, p1 - q1)
    d2 = cross(q2 - q1, p2 - q1)
    d3 = cross(p2 - p1, q1 - p1)
    d4 = cross(p2 - p1, q2 - p1)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    ):
        return True
    if abs(d1) <= eps and on_seg(q1, p1, q2):
        return True
    if abs(d2) <= eps and on_seg(q1, p2, q2):
        return True
    if abs(d3) <= eps and on_seg(p1, q1, p2):
        return True
    if abs(d4) <= eps and on_seg(p1, q2, p2):
        return True
    return False


def polygons_overlap(poly_a, poly_b, eps=1e-7):
    """Exact overlap/touch test for two simple 2D polygons without external dependencies."""
    pa = np.asarray(poly_a, dtype=np.float32)
    pb = np.asarray(poly_b, dtype=np.float32)
    if pa.ndim != 2 or pb.ndim != 2 or pa.shape[1] != 2 or pb.shape[1] != 2 or len(pa) < 3 or len(pb) < 3:
        raise ValueError('Invalid 2D polygon vertices')
    na, nb = len(pa), len(pb)
    for i in range(na):
        a1, a2 = pa[i], pa[(i + 1) % na]
        for j in range(nb):
            b1, b2 = pb[j], pb[(j + 1) % nb]
            if _segments_intersect(a1, a2, b1, b2):
                return True
    for pt in pa:
        if cv2.pointPolygonTest(pb, (float(pt[0]), float(pt[1])), True) >= -eps:
            return True
    for pt in pb:
        if cv2.pointPolygonTest(pa, (float(pt[0]), float(pt[1])), True) >= -eps:
            return True
    return False


def load_lane_observation_points(config, camera):
    """Load independent road-lane observation points configured for a scene."""
    raw = json.loads(Path(config).read_text(encoding='utf-8').lstrip('\ufeff'))
    scene = raw.get('scenes', {}).get(str(int(camera)))
    if scene is None:
        raise KeyError(f'Scene {camera} not found in {config}')
    return list(scene.get('lane_observation_points', []))


def validate_topology_observation_points(
    topology,
    observation_points,
    *,
    width=1280,
    height=960,
    fps=15.0,
    strict=True,
):
    """Validate arm polygon areas, pairwise non-overlap, and ZoneTransition.membership() on independent lane points."""
    if not topology or 'arms' not in topology:
        raise ValueError('Topology must contain road-arm polygons')
    arms = topology['arms']
    areas = {}
    for name, poly in arms.items():
        arr = np.asarray(poly, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3 or not np.isfinite(arr).all():
            raise ValueError(f'Invalid arm polygon for {name!r}')
        area = float(abs(cv2.contourArea(arr)))
        areas[name] = area
        if area < 1e-6:
            raise ValueError(f'Non-positive polygon area for arm {name!r}: {area}')

    arm_names = list(arms.keys())
    overlaps = []
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            n1, n2 = arm_names[i], arm_names[j]
            if polygons_overlap(arms[n1], arms[n2]):
                overlaps.append((n1, n2))

    if not observation_points:
        raise ValueError('observation_points must not be empty')

    zt = ZoneTransition(topology, width, height, fps)
    results = []
    mismatches = []
    for idx, item in enumerate(observation_points):
        if isinstance(item, dict):
            obs_id = str(item.get('id', f'pt_{idx}'))
            expected_arm = str(item['arm'])
            role = item.get('role')
            pt = tuple(float(v) for v in item['point'])
        else:
            expected_arm, raw_pt = item
            obs_id = f'{expected_arm}_{idx}'
            expected_arm = str(expected_arm)
            role = None
            pt = tuple(float(v) for v in raw_pt)
        if expected_arm not in arms:
            raise ValueError(f'Observation point {obs_id!r} references unknown arm {expected_arm!r}')
        actual_arm = zt.membership(pt)
        entry = {
            'id': obs_id,
            'expected_arm': expected_arm,
            'actual_arm': actual_arm,
            'role': role,
            'point': pt,
            'matched': actual_arm == expected_arm,
        }
        results.append(entry)
        if actual_arm != expected_arm:
            mismatches.append(entry)

    valid = (not overlaps) and (not mismatches)
    if strict and not valid:
        details = []
        if overlaps:
            details.append(f'overlapping arms={overlaps}')
        if mismatches:
            details.append(
                'membership mismatches='
                + ', '.join(
                    f"{m['id']}{m['point']}: expected {m['expected_arm']} got {m['actual_arm']}"
                    for m in mismatches
                )
            )
        raise ValueError('Topology observation-point validation failed: ' + '; '.join(details))

    return {
        'valid': valid,
        'areas': areas,
        'overlaps': overlaps,
        'mismatches': mismatches,
        'results': results,
    }


def load_topology(config, recognition, routes, topology_variant='v1'):
    if not isinstance(topology_variant, str) or topology_variant not in TOPOLOGY_VARIANTS:
        raise ValueError(f'Unsupported topology_variant {topology_variant!r}; expected one of {TOPOLOGY_VARIANTS}')
    cam_key = str(recognition['camera'])
    data = json.loads(Path(config).read_text(encoding='utf-8').lstrip('\ufeff'))['scenes'].get(cam_key)
    if data is None:
        if topology_variant != 'v1':
            raise KeyError(f'Scene {cam_key} not found for topology_variant={topology_variant!r}')
        return None
    if topology_variant == 'v1':
        raw_arms = data['arms']
    else:
        variants = data.get('arm_variants') or {}
        if topology_variant not in variants or not isinstance(variants[topology_variant], dict) or not variants[topology_variant]:
            raise ValueError(
                f'Scene {cam_key} does not configure arm_variants.{topology_variant} in {Path(config).name}'
            )
        raw_arms = variants[topology_variant]
        if set(raw_arms.keys()) != set(data['arms'].keys()):
            raise ValueError(
                f'Scene {cam_key} arm_variants.{topology_variant} arms {sorted(raw_arms)} '
                f'do not match base arms {sorted(data["arms"])}'
            )
    arms={k:transform(v,recognition['homography']).astype(np.float32) for k,v in raw_arms.items()}
    for a in arms.values():
        if not np.isfinite(a).all() or abs(cv2.contourArea(a))<1e-6:raise ValueError('Invalid arm polygon')
    if topology_variant != 'v1':
        arm_keys = list(arms.keys())
        for i in range(len(arm_keys)):
            for j in range(i + 1, len(arm_keys)):
                if polygons_overlap(arms[arm_keys[i]], arms[arm_keys[j]]):
                    raise ValueError(f'Overlapping arm polygons in {topology_variant}: {arm_keys[i]} vs {arm_keys[j]}')
    lookup={(a,b): (int(i),c) for a,b,i,c in data['routes']}
    if len(lookup)!=len(data['routes']) or any(a not in arms or b not in arms or a==b for a,b in lookup):
        raise ValueError('Invalid or duplicate directed road-arm pair')
    if len({i for i,c in lookup.values()})!=len(lookup):
        raise ValueError('Duplicate MOI IDs')
    official={int(r['moi_id']):r['movement'] for r in routes}
    if any(official.get(i)!=c for i,c in lookup.values()):raise ValueError('Road-arm mapping disagrees with official MOI')
    corner_ids={int(i) for i in data.get('corner_moi_ids',[])}
    if not corner_ids.issubset({i for i,c in lookup.values() if c=='right'}):
        raise ValueError('Corner exceptions must identify supported right-turn routes')
    result=dict(arms=arms,lookup=lookup,corner_moi_ids=corner_ids,turn_gate_enabled=bool(data.get("turn_gate_enabled",False)),
                zone_transition_enabled=bool(data.get("zone_transition_enabled",False)),zone_settings=data.get("zone_settings",{}))
    aux=data.get('auxiliary')
    if aux:
        aa={k:transform(v,recognition['homography']).astype(np.float32) for k,v in aux['arms'].items()}
        al={(a,b):(int(i),c) for a,b,i,c in aux['routes']}
        if any(not np.isfinite(p).all() or abs(cv2.contourArea(p))<1e-6 for p in aa.values()):raise ValueError('Invalid auxiliary polygon')
        if set(aa)&set(arms) or len(al)!=len(aux['routes']) or any(a not in aa or b not in aa or a==b for a,b in al):raise ValueError('Invalid auxiliary arm pairs')
        if len({i for i,c in al.values()})!=len(al) or any(i<1000 or i in official or c not in CLASSES for i,c in al.values()):raise ValueError('Auxiliary IDs must be distinct from official MOI IDs')
        result['auxiliary']=dict(arms=aa,lookup=al,zone_settings={**result['zone_settings'],**aux.get('zone_settings',{})})
    return result


def unit(v):
    return v/max(float(np.linalg.norm(v)),1e-9)


def median_smooth(p):
    p=np.asarray(p,float)
    return np.array([np.median(p[max(0,i-2):min(len(p),i+3)],axis=0) for i in range(len(p))])


def motion_evidence(s,w,h,fps):
    """Absolute displacement AND sustained movement; stops en route are allowed."""
    scale=np.array([w,h])/math.hypot(w,h)
    a=median_smooth(s[:,7:9])*scale
    c=median_smooth((s[:,1:3]+s[:,3:5])/2)*scale
    sizes=np.linalg.norm((s[:,3:5]-s[:,1:3])*scale,axis=1)
    med=float(np.median(sizes)); times=s[:,0]/fps
    k=max(2,min(len(s)//4,round(.4*fps)))
    da=np.median(a[-k:],axis=0)-np.median(a[:k],axis=0)
    dc=np.median(c[-k:],axis=0)-np.median(c[:k],axis=0)
    net=float(np.linalg.norm(da));cn=float(np.linalg.norm(dc))
    # Nonoverlapping temporal windows guard against accumulated pixel jitter.
    indices=np.unique(np.r_[0,np.searchsorted(times,np.arange(times[0]+.3,times[-1],.3)),len(s)-1]);indices=indices[indices<len(s)]
    d=np.linalg.norm(np.diff(c[indices],axis=0),axis=1)
    moving=int((d>=max(.003,.10*med)).sum()); path=float(d.sum())
    # A very large single-frame association jump is not evidence of travel.
    gaps=np.diff(s[:,0])
    rawcent=(s[:,1:3]+s[:,3:5])/2*scale
    rawjump=np.linalg.norm(np.diff(rawcent,axis=0),axis=1)
    jump_limit=np.maximum(.045,.80*np.maximum(sizes[:-1],sizes[1:]))*np.maximum(1,gaps)
    suspicious=bool(np.any(rawjump>jump_limit))
    # Terminal movement: a stopped/occluded vehicle must not be an inferred exit.
    sel=np.where(times>=times[-1]-.8)[0];recent=c[sel]
    if len(recent)>=4:
        kk=max(1,len(recent)//3);terminal=np.median(recent[-kk:],axis=0)-np.median(recent[:kk],axis=0)
    else:terminal=np.zeros(2)
    terminal_net=float(np.linalg.norm(terminal))
    diag=dict(net_displacement=round(net,6),center_displacement=round(cn,6),moving_windows=moving,terminal_displacement=round(terminal_net,6),suspicious_jump=suspicious)
    if suspicious:return None,'association_jump',diag
    if net<max(.035,.35*med) or cn<max(.025,.25*med) or moving<3 or path<.035 or float(unit(da)@unit(dc))<.6:
        return None,'stationary_or_jitter',diag
    if terminal_net<max(.005,.07*float(np.median(sizes[-k:]))):return None,'stationary_at_exit',diag
    return dict(anchor=a,center=c,terminal=terminal,scale=scale),None,diag


def arm_at(points, arms):
    # A single outlier cannot assign a road arm. Use a majority of observed points.
    hits=[]
    for name,poly in arms.items():
        n=sum(cv2.pointPolygonTest(poly,tuple(map(float,p)),False)>=0 for p in points)
        if n>=max(2,math.ceil(.60*len(points))):hits.append(name)
    return hits[0] if len(hits)==1 else None


def choose_topology(s,evidence,topology,routes,fps):
    # These zones distinguish complete origin/destination arms, not lane numbers.
    p=evidence['anchor']/evidence['scale'];k=max(3,min(len(p)//4,round(.5*fps)))
    entry=arm_at(p[:k],topology['arms']);exit_=arm_at(p[-k:],topology['arms'])
    detail=dict(entry_arm=entry,exit_arm=exit_)
    if entry is None or exit_ is None:return None,'unknown_entry_or_exit_arm',detail
    if entry==exit_:return None,'same_arm_or_uturn',detail
    # Require evidence between the two arms, not a tracker jump directly from one to another.
    pa,pb=topology['arms'][entry],topology['arms'][exit_]
    outside=[i for i,v in enumerate(p) if cv2.pointPolygonTest(pa,tuple(map(float,v)),False)<0 and cv2.pointPolygonTest(pb,tuple(map(float,v)),False)<0]
    detail['inter_arm_observations']=len(outside)
    missing_central=len(outside)<max(3,round(.25*fps))
    # Check the two arms appear in order; forbid travel through a third known arm.
    for name,poly in topology['arms'].items():
        if name not in (entry,exit_) and sum(cv2.pointPolygonTest(poly,tuple(map(float,v)),False)>=0 for v in p)>=max(3,round(.5*fps)):
            return None,'conflicting_road_arm',detail
    match=topology['lookup'].get((entry,exit_))
    if match is None:return None,'unsupported_arm_pair',detail
    moi,movement=match
    r=next(r for r in routes if int(r['moi_id'])==moi)
    if missing_central:
        # Adjacent roads may touch or nearly touch on a short curbside turn.
        # Do not require three samples in the artificial gap between polygons.
        # Exception is camera/MOI-specific, with both distinct arms already
        # established, true chronological progression and unique directional
        # route evidence. Other movements retain the previous traversal check.
        if moi not in topology.get('corner_moi_ids',set()) or movement!='right':
            return None,'missing_intersection_traversal',detail
        start_hits=[j for j,v in enumerate(p) if cv2.pointPolygonTest(pa,tuple(map(float,v)),False)>=0 and cv2.pointPolygonTest(pb,tuple(map(float,v)),False)<0]
        end_hits=[j for j,v in enumerate(p) if cv2.pointPolygonTest(pb,tuple(map(float,v)),False)>=0 and cv2.pointPolygonTest(pa,tuple(map(float,v)),False)<0]
        if len(start_hits)<k or len(end_hits)<k or max(start_hits)>=min(end_hits):
            return None,'corner_transition_unconfirmed',detail
        try:path=resample(evidence['anchor'],96)
        except ValueError:return None,'corner_transition_unconfirmed',detail
        ok,err,cov=corridor_score(path,r['path'])
        competitors=[]
        for alt in routes:
            if int(alt['moi_id'])==moi:continue
            good,score_alt,_=corridor_score(path,alt['path'])
            if good:competitors.append(score_alt)
        detail.update(corner_match_score=round(float(err),6),corner_coverage=round(float(cov),6),corner_alternatives=len(competitors))
        if not ok or cov<.95 or (competitors and min(competitors)-err<.012):
            return None,'corner_route_unconfirmed',detail
        return r,'matched_short_corner',detail
    return r,'matched_road_arms',detail


def choose_guarded(evidence,routes):
    """Fallback for other known cameras: all semantic candidates compete.
    Require terminal heading and extrapolated exit support; reject ambiguity.
    """
    try:p=resample(evidence['anchor'],96)
    except ValueError:return None,'invalid_path',{}
    candidates=[]
    for r in routes:
        ok,score,cover=corridor_score(p,r['path'])
        if not ok:continue
        q=np.asarray(r['path']);L=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum())
        k=max(2,len(q)//5);v=unit(q[-1]-q[-1-k]);t=unit(p[-1]-p[-max(5,len(p)//8)])
        tail=float(v@t);off=p[-1]-q[-1];along=float(off@v);lateral=float(np.linalg.norm(off-along*v))
        tol=min(.075,max(.025,.35*L))
        if tail<.75 or along<-.012 or lateral>tol:continue
        candidates.append((float(score+.50*lateral+.025*(1-tail)),r,cover,tail))
    candidates.sort(key=lambda v:v[0]); detail=dict(candidate_count=len(candidates))
    if not candidates:return None,'no_verified_route',detail
    e,r,c,t=candidates[0];detail.update(match_score=e,coverage=c,terminal_heading_agreement=t)
    # A close alternative cannot silently become straight. Also preserve unique MOI ID.
    if len(candidates)>1 and candidates[1][0]-e<.015:
        detail['alternative_moi']=int(candidates[1][1]['moi_id']);return None,'ambiguous_verified_moi',detail
    return r,'matched_guarded_route',detail


def resolve_verified(samples,roi,routes,w,h,fps,completion,topology=None):
    s=np.asarray(samples,float);row=dict(observations=len(s))
    if not np.isfinite(s).all() or not len(s):return dict(**row,status='invalid_samples')
    if not any(overlap(b,roi) for b in s[:,1:5]):return dict(**row,status='never_in_roi')
    if len(s)<12 or np.any(np.diff(s[:,0])<=0) or np.diff(s[:,0]).max()>fps:
        return dict(**row,status='insufficient_track_quality')
    ev,reason,diag=motion_evidence(s,w,h,fps);row.update(diag)
    if ev is None:return dict(**row,status=reason)
    # Completion must be based on the most recent observations, not an earlier exit.
    if completion=='observed_roi_exit':
        if len(s)<4 or not np.all(np.diff(s[-3:,0])==1) or any(overlap(b,roi) for b in s[-3:,1:5]):
            return dict(**row,status='unconfirmed_roi_exit')
        # Last movement must go outward from ROI (signed distance decreases).
        center=ev['center']/ev['scale'];k=max(3,min(len(center)//2,round(.8*fps)))
        poly=(np.asarray(roi)*[w,h]).astype(np.float32)
        prev=np.median(center[-k:-k//2],axis=0);last=np.median(center[-max(1,k//3):],axis=0)
        d0=cv2.pointPolygonTest(poly,tuple(map(float,prev*[w,h])),True)
        d1=cv2.pointPolygonTest(poly,tuple(map(float,last*[w,h])),True)
        if d0-d1<.003*math.hypot(w,h):return dict(**row,status='no_outward_roi_motion')
    elif completion=='inferred_image_edge_exit':
        x1,y1,x2,y2=s[-1,1:5];dx,dy=ev['terminal'];sc=ev['scale']
        if not ((x1<=.02 and dx<-.006*sc[0]) or (x2>=.98 and dx>.006*sc[0]) or (y1<=.02 and dy<-.006*sc[1]) or (y2>=.98 and dy>.006*sc[1])):
            return dict(**row,status='lost_or_not_completed')
    else:return dict(**row,status='lost_or_not_completed')
    row['completion']=completion
    route,method,extra=(choose_topology(s,ev,topology,routes,fps) if topology else choose_guarded(ev,routes));row.update(extra)
    if route is None:return dict(**row,status=method)
    vote=Counter()
    for v in s:vote[int(v[6])]+=float(v[5])
    cls=vote.most_common(1)[0][0]
    if cls not in (2,5,7):return dict(**row,status='excluded_class')
    return dict(**row,status='counted' if route['movement'] in CLASSES else 'other_movement',moi_id=int(route['moi_id']),movement=route['movement'],vehicle_class='Truck' if cls==7 else 'Car',match_method=method)


def draw_topology(im,topology):
    if topology is None:return im
    h,w=im.shape[:2];d=np.array([w,h]);layer=im.copy()
    for name,poly in topology['arms'].items():
        q=np.rint(poly*d).astype(np.int32);cv2.fillPoly(layer,[q],(160,100,50));cv2.polylines(im,[q],True,(255,190,90),2,cv2.LINE_AA)
        p=np.rint(q.mean(axis=0)).astype(int);cv2.putText(im,name,tuple(p),0,.65,(255,255,255),2,cv2.LINE_AA)
    aux=topology.get('auxiliary',{})
    for name,poly in aux.get('arms',{}).items():
        q=np.rint(poly*d).astype(np.int32);cv2.fillPoly(layer,[q],(160,100,50));cv2.polylines(im,[q],True,(255,190,90),2,cv2.LINE_AA)
        center=tuple(np.rint(q.mean(axis=0)).astype(int));cv2.putText(im,name,center,0,.55,(255,255,255),2,cv2.LINE_AA)
    for a,b in aux.get('lookup',{}):
        p=tuple(np.rint(aux['arms'][a].mean(axis=0)*d).astype(int));q=tuple(np.rint(aux['arms'][b].mean(axis=0)*d).astype(int))
        cv2.arrowedLine(im,p,q,COLORS['straight'],3,cv2.LINE_AA,tipLength=.16)
    return cv2.addWeighted(layer,.12,im,.88,0)
