"""Known-camera recognition and conservative directed MOI counting (Stage 9).
No camera name, official GT counts, or GRU predictions used to choose a scene.
Digitized arrows are approximate, not per-vehicle ground truth.
"""
import json, math
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from utils.match_aic21_moi import resample, smooth, score

CANVAS=(800,450)
CLASSES=('left','straight','right')
COLORS={'left':(0,165,255),'straight':(65,220,80),'right':(255,145,30),'other':(160,160,160)}


def decode(path):
    im=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),1)
    if im is None:raise ValueError(f'Cannot decode {path}')
    return im


def transform(points,H):
    p=np.asarray(points,float)
    return cv2.perspectiveTransform(p.reshape(-1,1,2).astype(np.float64),np.asarray(H,float)).reshape(p.shape)


class SceneLibrary:
    def __init__(self, config, images):
        self.scenes = json.loads(
        Path(config).read_text(encoding="utf-8").removeprefix("\ufeff")
        )["scenes"] 
        self.sift=cv2.SIFT_create(nfeatures=1600)
        self.matcher=cv2.BFMatcher(cv2.NORM_L2)
        self.refs={}
        for key,s in self.scenes.items():
            im=decode(Path(images)/s['reference'])
            if list(im.shape[:2][::-1])!=s['screenshot_size']:raise ValueError(f'Reference dimensions changed: {key}')
            self.refs[key]=self.describe(im,reference=True)

    def describe(self,im,reference=False):
        im=cv2.resize(im,CANVAS,interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        mask=np.full(gray.shape,255,np.uint8)
        # Suppress red official arrows/labels and green ROI markings in the gallery.
        if reference:
            b,g,r=cv2.split(im.astype(np.int16)); marked=((r>125)&(r-g>50)&(r-b>50))|((g>130)&(g-r>65)&(g-b>55))
            mask[cv2.dilate(marked.astype(np.uint8),np.ones((7,7),np.uint8))>0]=0
        mask[:12,:]=0
        kp,des=self.sift.detectAndCompute(gray,mask)
        return np.float32([k.pt for k in kp]).reshape(-1,2),des

    def match_one(self,im):
        h,w=im.shape[:2]; q,qd=self.describe(im)
        ranked=[]
        if qd is None or len(qd)<2:return {'status':'unknown','reason':'insufficient_features','candidates':[]}
        for key,(r,rd) in self.refs.items():
            sw,sh=self.scenes[key]['screenshot_size']
            if abs((w/h)/(sw/sh)-1)>.02 or rd is None:continue
            pairs=self.matcher.knnMatch(rd,qd,k=2)
            good=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<.73*b.distance]
            # One reference point per query point, avoiding repeated destinations.
            unique={}
            for m in sorted(good,key=lambda x:x.distance):unique.setdefault(m.trainIdx,m)
            good=list(unique.values())
            if len(good)<20:continue
            x=np.float32([r[m.queryIdx] for m in good]);y=np.float32([q[m.trainIdx] for m in good])
            H,mask=cv2.findHomography(x,y,cv2.RANSAC,3.0)
            if H is None or mask is None or not np.isfinite(H).all():continue
            mask=mask.ravel().astype(bool);n=int(mask.sum());frac=n/len(good)
            if n<4:continue
            grid=np.array([[a,b] for a in [0,400,800] for b in [0,225,450]],float)
            shift=float(np.max(np.linalg.norm(transform(grid,H)-grid,axis=1))/math.hypot(*CANVAS))
            if not math.isfinite(shift):continue
            coverage=float(cv2.contourArea(cv2.convexHull(x[mask]))/(CANVAS[0]*CANVAS[1]))
            cells=len({(min(3,int(xx/200)),min(2,int(yy/150))) for xx,yy in x[mask]})
            ok=n>=25 and frac>=.45 and coverage>=.06 and cells>=4 and shift<=.035
            norm=np.diag([1/CANVAS[0],1/CANVAS[1],1.])@H@np.diag([*CANVAS,1.])
            ranked.append(dict(camera=int(key),inliers=n,inlier_ratio=round(frac,4),coverage=round(coverage,4),cells=cells,shift=round(shift,5),valid=bool(ok),homography=norm.tolist()))
        ranked.sort(key=lambda z:z['inliers'],reverse=True)
        valid=[z for z in ranked if z['valid']]
        if not valid:return {'status':'unknown','reason':'no_geometry_consistent_reference','candidates':ranked[:3]}
        best=valid[0]
        if len(valid)>1 and best['inliers']<1.5*valid[1]['inliers']:
            return {'status':'unknown','reason':'ambiguous_scene','candidates':ranked[:3]}
        return dict(status='recognized',**best,candidates=ranked[:3])

    def recognize(self,frames,min_agree=2):
        votes=[self.match_one(im) for im in frames]
        yes=[v for v in votes if v['status']=='recognized'];c=Counter(v['camera'] for v in yes)
        if not c:return dict(status='unknown',reason='no_recognized_frame',frames=votes)
        cam,n=c.most_common(1)[0]
        if n<min_agree or len(c)>1:return dict(status='unknown',reason='insufficient_or_conflicting_votes',frames=votes)
        b=max((v for v in yes if v['camera']==cam),key=lambda v:v['inliers'])
        # A fixed viewpoint must remain stable across the accepted keyframes.
        grid=np.array([[x,y] for x in (0.,.5,1.) for y in (0.,.5,1.)]);base=transform(grid,b['homography'])
        if any(np.max(np.linalg.norm((transform(grid,v['homography'])-base)*np.array(CANVAS),axis=1))/math.hypot(*CANVAS)>.02 for v in yes):
            return dict(status='unknown',reason='unstable_view',frames=votes)
        return {**b,'agreeing_frames':n,'frames':votes}

    def calibrated(self,recognition,aspect):
        if recognition['status']!='recognized':raise ValueError('Unknown scene cannot load templates')
        s=self.scenes[str(recognition['camera'])];H=recognition['homography'];scale=np.array([aspect,1.])/math.hypot(aspect,1.)
        roi=transform(s['roi_normalized'],H).astype(np.float32)
        if not np.isfinite(roi).all() or not cv2.isContourConvex(roi):raise ValueError('Invalid transformed ROI')
        routes=[]
        for r in s['routes']:
            xy=transform(r['points'],H)
            routes.append({**r,'points_query':xy.tolist(),'path':resample(xy*scale,24)})
        return roi,routes


def choose_route(path,routes,margin=.006):
    good=[]
    for r in routes:
        ok,err,cov=score(path,r['path'])
        if ok:good.append((err,cov,r))
    good.sort(key=lambda z:z[0])
    if not good:return None,'insufficient_moi_match',None,None
    e,c,r=good[0]
    # Different MOI paths with the same semantics are still ambiguous for official MOI output.
    if len(good)>1 and good[1][0]-e<margin:return None,'ambiguous_moi',e,c
    return r,'matched',e,c


def corridor_score(path, ref):
    """Experimental broader corridor for schematic arrows and parallel lanes.
    Compare reference -> observed path in order, plus observed terminal motion
    and extrapolated exit heading. No GT fitted thresholds. Not an official scorer.
    """
    p=np.asarray(path,float);r=np.asarray(ref,float)
    L=float(np.linalg.norm(np.diff(r,axis=0),axis=1).sum())
    if L<.032:return False,1e6,0.
    dist=np.linalg.norm(r[:,None,:]-p[None,:,:],axis=-1);ids=dist.argmin(axis=1);ds=dist[np.arange(len(r)),ids]
    k=max(2,len(r)//5);j0=int(np.median(ids[:k]));j1=int(np.median(ids[-k:]));
    # Wider than the weak-label matcher, but shorter arrows have narrower tolerance.
    tol=min(.095,max(.035,.50*L));cover=float(np.mean(ds<=tol));order=float(np.mean(np.diff(ids)>=-2));mean=float(ds.mean())
    def unit(v):return v/max(np.linalg.norm(v),1e-9)
    def tangent(j):return unit(p[min(len(p)-1,j+5)]-p[max(0,j-5)])
    a=unit(r[k]-r[0]);b=unit(r[-1]-r[-1-k]);u0=float(a@tangent(j0));u1=float(b@tangent(j1));terminal=float(b@unit(p[-1]-p[-max(4,len(p)//8)]))
    off=p[-1]-r[-1];along=float(off@b);lateral=float(np.linalg.norm(off-along*b))
    # The observed vehicle must progress along most of the arrow and leave in its direction.
    step=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()/(len(p)-1));span=(j1-j0)*step/L
    valid=(cover>=.80 and mean<=tol*.72 and np.quantile(ds,.9)<=tol*1.3 and order>=.90 and span>=.43 and u0>=.45 and u1>=.55 and terminal>=.65 and along>=-tol*.55 and lateral<=tol*1.10)
    val=mean+.35*float(np.quantile(ds,.9))+.25*lateral+.018*(1-min(u0,u1,terminal))
    return bool(valid),float(val),cover


def choose_corridor(path,routes):
    good=[]
    for r in routes:
        ok,err,cov=corridor_score(path,r['path'])
        if ok:good.append((err,cov,r))
    good.sort(key=lambda x:x[0])
    if not good:return None,'insufficient_corridor_match',None,None
    e,c,r=good[0]
    if len(good)>1 and good[1][0]-e<.012:return None,'ambiguous_corridor',e,c
    return r,'matched_corridor',e,c


def overlap(box,roi):
    x1,y1,x2,y2=box
    if x2<=x1 or y2<=y1:return False
    rect=np.float32([[x1,y1],[x2,y1],[x2,y2],[x1,y2]])
    return cv2.intersectConvexConvex(rect,roi)[0]>1e-9


def exit_event(s,roi,fps,end):
    inside=np.array([overlap(b,roi) for b in s[:,1:5]],bool)
    if not inside.any():return None,'never_in_roi'
    for i in range(1,len(s)-1):
        if inside[i-1] and not inside[i] and not inside[i+1] and s[i+1,0]==s[i,0]+1 and s[i,0]-s[i-1,0]<=fps:
            return (i+1,int(s[i+1,0]),'observed_roi_exit'),None
    if not inside[-1]:return None,'unconfirmed_roi_exit'
    # Explicitly separate heuristic frame-edge loss from observed full-box ROI departure.
    event=int(s[-1,0])+max(1,math.ceil(.5*fps))
    if event>=end:return None,'right_censored'
    recent=s[s[:,0]>=s[-1,0]-max(2,math.ceil(.5*fps))]
    if len(recent)>=3:
        p=(recent[:,1:3]+recent[:,3:5])/2;dx,dy=p[-1]-p[0];x1,y1,x2,y2=s[-1,1:5]
        if (x1<=.02 and dx<-.006) or (x2>=.98 and dx>.006) or (y1<=.02 and dy<-.006) or (y2>=.98 and dy>.006):
            return (len(s)-1,event,'inferred_image_edge_exit'),None
    return None,'lost_or_not_completed'


def count_tracks(data,roi,routes,end=None,policy="strict"):
    m=data['metadata'];w,h=m['original_size'];fps=float(m['fps']);end=min(int(m['processed_frames']),end if end is not None else int(m['processed_frames']))
    scale=np.array([w,h])/math.hypot(w,h);fields=data['sample_fields'];idx=[fields.index(k) for k in ['frame_index','x1','y1','x2','y2','confidence','coco_class_id','anchor_x','anchor_y']]
    rows=[];seen=set()
    for t in data['tracks']:
        tid=int(t['track_id'])
        if tid in seen:raise ValueError('Duplicate track ID')
        seen.add(tid);s=np.array([[r[j] for j in idx] for r in t['samples']],float).reshape(-1,9)
        if not np.isfinite(s).all() or np.any(np.diff(s[:,0])<=0):raise ValueError('Invalid samples')
        s=s[s[:,0]<end]
        if not len(s):continue
        row=dict(track_id=tid,first_frame=int(s[0,0]),last_frame=int(s[-1,0]))
        hit,reason=exit_event(s,roi,fps,end)
        if hit is None:rows.append(dict(**row,status=reason));continue
        k,event,kind=hit;s=s[:k+1];row.update(event_frame=event,completion=kind,observations=len(s))
        if len(s)<12 or np.diff(s[:,0]).max()>fps or np.linalg.norm((s[-1,7:9]-s[0,7:9])*scale)<.035:
            rows.append(dict(**row,status='insufficient_track_quality'));continue
        try:p=resample(smooth(s[:,7:9])*scale,96)
        except ValueError:rows.append(dict(**row,status='invalid_path'));continue
        route,reason,e,c=choose_route(p,routes)
        if route is None and policy=='corridor' and reason=='insufficient_moi_match':
            route,reason,e,c=choose_corridor(p,routes)
        if route is None:rows.append(dict(**row,status=reason));continue
        vote=Counter()
        for r in s:vote[int(r[6])]+=float(r[5])
        cls=vote.most_common(1)[0][0]
        if cls not in (2,5,7):rows.append(dict(**row,status='excluded_class'));continue
        row.update(moi_id=route['moi_id'],movement=route['movement'],vehicle_class='Truck' if cls==7 else 'Car',match_score=e,coverage=c,match_method=reason)
        rows.append(dict(**row,status='counted' if route['movement'] in CLASSES else 'other_movement'))
    events=sorted([r for r in rows if r['status']=='counted'],key=lambda r:r['event_frame'])
    counts={c:{v:sum(r['movement']==c and r['vehicle_class']==v for r in events) for v in ('Car','Truck')} for c in CLASSES}
    return rows,events,dict(frames=end,counts=counts,total=len(events),status=dict(Counter(r['status'] for r in rows)),completion_types=dict(Counter(r['completion'] for r in events)),moi_counts=dict(Counter(str(r['moi_id']) for r in events)))


def overlay(im,roi,routes,events=()):
    im=im.copy();h,w=im.shape[:2];d=np.array([w,h]);cv2.polylines(im,[np.rint(roi*d).astype(np.int32)],True,(0,230,255),2,cv2.LINE_AA)
    for r in routes:
        p=np.rint(np.array(r['points_query'])*d).astype(np.int32);c=COLORS[r['movement']];cv2.polylines(im,[p],False,c,3,cv2.LINE_AA);cv2.arrowedLine(im,tuple(p[-2]),tuple(p[-1]),c,3,cv2.LINE_AA,tipLength=.2);cv2.putText(im,str(r['moi_id']),tuple(p[len(p)//2]),0,.6,(255,255,255),2,cv2.LINE_AA)
    return im
