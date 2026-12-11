"""Match directed trajectory observations to digitized official scene arrows; weak labels only."""
import argparse,csv,gzip,json,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import cv2,numpy as np

class Source:
    def __init__(self,p):
        self.p=Path(p);self.z=zipfile.ZipFile(p) if self.p.is_file() else None
        self.prefix=''
        if self.z:
            m=[x for x in self.z.namelist() if x.endswith('dataset_manifest.json')]
            if len(m)!=1:raise ValueError('Expected one stage1 manifest')
            self.prefix=m[0][:-len('dataset_manifest.json')]
    def read(self,p):return self.z.read(self.prefix+p) if self.z else (self.p/p).read_bytes()
    def close(self):
        if self.z:self.z.close()

def resample(p,n=64):
    p=np.asarray(p,float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all():raise ValueError('Bad path')
    d=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];k=np.r_[True,np.diff(d)>1e-9]
    if d[-1]<1e-6:raise ValueError('Stationary')
    return np.column_stack([np.interp(np.linspace(0,d[-1],n),d[k],p[k,i]) for i in range(2)])

def smooth(p):
    p=np.array(p,float);q=p.copy()
    if len(p)>=5:q[2:-2]=np.median(np.stack([p[i:len(p)-4+i] for i in range(5)]),axis=0)
    return q

def alignment(a,b):
    """Conservative check of screenshot vs stage1 preview; no spatial warp."""
    def gray(x):return cv2.cvtColor(cv2.resize(x,(800,450)),cv2.COLOR_BGR2GRAY)
    s=cv2.SIFT_create(nfeatures=1800);ka,da=s.detectAndCompute(gray(a),None);kb,db=s.detectAndCompute(gray(b),None)
    if da is None or db is None:return False,None,0
    pairs=cv2.BFMatcher().knnMatch(da,db,k=2);g=[m for p in pairs if len(p)==2 for m,n in [p] if m.distance<.73*n.distance]
    if len(g)<12:return False,None,len(g)
    x=np.float32([ka[m.queryIdx].pt for m in g]);y=np.float32([kb[m.trainIdx].pt for m in g]);H,mask=cv2.findHomography(x,y,cv2.RANSAC,3.)
    if H is None:return False,None,0
    grid=np.float32([[x,y] for x in [80,400,720] for y in [45,225,405]]).reshape(-1,1,2);shift=float(np.max(np.linalg.norm(cv2.perspectiveTransform(grid,H)-grid,axis=2))/np.hypot(800,450));n=int(mask.sum())
    return bool(n>=12 and n/len(g)>=.35 and shift<=.035),round(shift,4),n

def score(t,r):
    d=np.linalg.norm(r[:,None,:]-t[None,:,:],axis=-1);i=d.argmin(axis=1);d=d[np.arange(len(r)),i]
    L=float(np.linalg.norm(np.diff(r,axis=0),axis=1).sum());step=float(np.linalg.norm(np.diff(t,axis=0),axis=1).sum()/(len(t)-1));k=len(r)//5
    a,b=int(np.median(i[:k])),int(np.median(i[-k:]));span=(b-a)*step/max(L,1e-9);tol=min(.038,max(.014,.25*L))
    mean=float(d.mean());q=float(np.quantile(d,.9));cover=float((d<=tol).mean());order=float((np.diff(i)>=-1).mean())
    def cos(x,y):return float(np.dot(x,y)/max(np.linalg.norm(x)*np.linalg.norm(y),1e-9))
    def tangent(j):return t[min(len(t)-1,j+3)]-t[max(0,j-3)]
    heading=min(cos(tangent(a),r[k]-r[0]),cos(tangent(b),r[-1]-r[-1-k]));val=mean+.5*q+.01*(1-heading)
    valid=L>=.032 and cover>=.85 and mean<=min(.026,tol*.78) and q<=tol and d[0]<=tol and d[-1]<=tol and span>=.55 and order>=.90 and heading>=.5
    return bool(valid),val,cover

def choose(t,refs):
    good=[]
    for r in refs:
        ok,s,c=score(t,r['path'])
        if ok:good.append((s,c,r))
    good.sort(key=lambda x:x[0])
    if not good:return None,'insufficient_match',None,None,None
    s,c,r=good[0];gap=good[1][0]-s if len(good)>1 else None
    if gap is not None and gap<.006:return None,'ambiguous',s,c,gap
    return r,'matched',s,c,gap

def csv_write(p,rows):
    if rows:
        with p.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('data/aic21_processed/stage1'));p.add_argument('--clusters',type=Path,default=Path('data/aic21_processed/stage2/track_assignments.csv'));p.add_argument('--images',type=Path,default=Path('data/AIC21_Track1_Vehicle_Counting/screen_shot_with_roi_and_movement'));p.add_argument('--templates',type=Path,default=Path('configs/aic21_moi_templates.json'));p.add_argument('--output',type=Path,default=Path('data/aic21_processed/stage3'));run(p.parse_args())

def run(a):
    cv2.setNumThreads(2);src=Source(a.input);manifest=json.loads(src.read('dataset_manifest.json'));templates=json.loads(a.templates.read_text(encoding='utf-8'));a.output.mkdir(parents=True,exist_ok=True);(a.output/'previews').mkdir(exist_ok=True)
    with a.clusters.open(encoding='utf-8-sig') as f:assign={(r['video'],int(r['track_id'])):r['cluster_id'] for r in csv.DictReader(f)}
    summary=[];rows=[];review=[];skipped=[];rejects=[];colors={'left':(0,180,255),'straight':(65,220,80),'right':(255,145,30)}
    for v in manifest['videos']:
        cam=str(v['camera']);video=v['video'];stem=Path(video).stem;split=v['split']
        if split=='test' or cam not in templates:skipped.append(dict(video=video,split=split,reason='heldout_test' if split=='test' else 'highway_not_used'));continue
        data=json.loads(gzip.decompress(src.read(f'trajectories/{stem}.json.gz')));meta=data['metadata'];w,h=meta['original_size'];scale=np.array([w,h])/np.hypot(w,h);tmp=templates[cam]
        if tmp['split']!=split or tuple(tmp['screenshot_size'])!=(w,h):raise ValueError(f'Split/resolution mismatch {video}')
        official=cv2.imdecode(np.frombuffer((a.images/f'cam_{cam}.jpg').read_bytes(),np.uint8),1);prev=cv2.imdecode(np.frombuffer(src.read(f'previews/{stem}.jpg'),np.uint8),1);aligned,shift,inliers=alignment(official,prev)
        counts=Counter();reasons=Counter();xi,yi=map(data['sample_fields'].index,['anchor_x','anchor_y']);refs=[{**r,'path':resample(np.array(r['points'])*scale,24)} for r in tmp['routes']];reviewed={r['cluster_id']:{**r,'path':resample(np.array(r['points'])*scale,24)} for r in tmp.get('reviewed_cluster_routes',[]) if r['video']==video};local=[]
        for t in data['tracks']:
            tid=t['track_id'];cid=assign.get((video,tid))
            if cid is None:continue
            counts['eligible']+=1;base=dict(video=video,camera=int(cam),split=split,track_id=tid,cluster_id=cid)
            if not aligned or not meta['full_video']:reason='uncertain_alignment' if not aligned else 'incomplete_video';reasons[reason]+=1;rejects.append({**base,'reason':reason});continue
            try:path=resample(smooth([[s[xi],s[yi]] for s in t['samples']])*scale,96)
            except ValueError:rejects.append({**base,'reason':'invalid'});continue
            r,reason,s,c,gap=choose(path,refs);label_source='digitized_official_arrow_weak_not_gt'
            if cid in reviewed:
                rr=reviewed[cid];ok,ss,cc=score(path,rr['path'])
                if ok and r is not None and r['movement']!=rr['movement']:
                    r=None;reason='conflicting_reviewed_template'
                elif ok and r is None:
                    r,reason,s,c,gap=rr,'matched_reviewed_cluster',ss,cc,None;label_source='reviewed_cluster_medoid_weak_not_gt'
            reasons[reason]+=1
            if r is None:rejects.append({**base,'reason':reason});continue
            local.append(dict(**base,movement=r['movement'],official_moi_id=r['moi_id'],label_source=label_source,aspect_ratio=w/h,frame_start=t['first_frame'],frame_end=t['last_frame'],vehicle_class=t['vehicle_class_prediction'],match_score=round(s,6),coverage=round(c,4),margin=None if gap is None else round(gap,6),trajectory=(resample(path,32)/scale).round(6).tolist()))
        groups=defaultdict(list)
        for x in local:groups[x['cluster_id']].append(x)
        accepted=[]
        for x in local:
            members=groups[x['cluster_id']];ratio=sum(y['movement']==x['movement'] for y in members)/len(members);x['cluster_matched_agreement']=round(ratio,4);x['status']='accepted' if x['cluster_id']!='noise' and len(members)>=3 and ratio>=.8 else 'review';review.append({k:v for k,v in x.items() if k!='trajectory'})
            if x['status']=='accepted':accepted.append(x);counts[x['movement']]+=1
            else:rejects.append({k:x[k] for k in ['video','camera','split','track_id','cluster_id']}|{'reason':'cluster_review'})
        rows.extend(accepted);summary.append(dict(video=video,camera=int(cam),split=split,view_aligned=aligned,view_shift=shift,inliers=inliers,eligible=counts['eligible'],matched=len(local),accepted=len(accepted),left=counts['left'],straight=counts['straight'],right=counts['right'],ambiguous=reasons['ambiguous'],unmatched=counts['eligible']-len(local),review=len(local)-len(accepted)))
        bg=cv2.resize(official,(960,round(960*h/w)));H,W=bg.shape[:2];dim=np.array([W,H]);base=bg.copy()
        for r in tmp['routes']:
            q=np.round(np.array(r['points'])*dim).astype(np.int32);col=colors[r['movement']];cv2.polylines(base,[q],False,col,3,cv2.LINE_AA);cv2.arrowedLine(base,tuple(q[-2]),tuple(q[-1]),col,3,cv2.LINE_AA,tipLength=.18);cv2.putText(base,f"M{r['moi_id']}",tuple(q[len(q)//2]),0,.55,(255,255,255),2,cv2.LINE_AA)
        for r in reviewed.values():
            q=np.round(np.array(r['points'])*dim).astype(np.int32);cv2.polylines(base,[q],False,colors[r['movement']],2,cv2.LINE_AA);cv2.putText(base,f"C{r['cluster_id'].rsplit('c',1)[-1]}",tuple(q[len(q)//2]),0,.44,(255,255,255),1,cv2.LINE_AA)
        overlay=bg.copy()
        for mov in colors:
            aa=[x for x in accepted if x['movement']==mov];stride=max(1,len(aa)//100)
            for x in aa[::stride]:q=np.round(np.array(x['trajectory'])*dim).astype(np.int32);cv2.polylines(overlay,[q],False,colors[mov],1,cv2.LINE_AA)
        im=cv2.addWeighted(bg,.45,overlay,.55,0)
        for img,lab in [(base,f'{stem}: digitized reference arrows'),(im,f"weak labels L {counts['left']} S {counts['straight']} R {counts['right']}")]:cv2.rectangle(img,(0,0),(W,30),(20,20,20),-1);cv2.putText(img,lab,(8,21),0,.6,(255,255,255),1,cv2.LINE_AA)
        ok,buf=cv2.imencode('.jpg',np.vstack([base,im]),[cv2.IMWRITE_JPEG_QUALITY,85]);(a.output/'previews'/f'{stem}.jpg').write_bytes(buf.tobytes());print(summary[-1],flush=True)
    csv_write(a.output/'label_summary.csv',summary);csv_write(a.output/'match_review.csv',review);csv_write(a.output/'unknown_tracks.csv',rejects)
    for split in ['train','val']:
        with (a.output/f'movement_{split}.jsonl').open('w',encoding='utf-8') as f:
            for r in rows:
                if r['split']==split:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    report={'scope':'weak movement labels, not counting GT or independent classification evaluation; test withheld','splits':{s:dict(Counter(r['movement'] for r in rows if r['split']==s)) for s in ['train','val']},'videos':summary,'skipped':skipped,'eligible':sum(x['eligible'] for x in summary),'matched':sum(x['matched'] for x in summary),'accepted':len(rows)}
    (a.output/'label_report.json').write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
    )   
if __name__=='__main__':main()
