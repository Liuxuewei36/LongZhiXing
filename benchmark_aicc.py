"""Real-road class-agnostic detection and ByteTrack reference evaluation.
Uses the project's YOLODetector, but an independent Ultralytics ByteTrack adapter.
No synthetic data preparation and no fabricated lane configuration.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from utils.prepare_real_dataset import load_annotations, audit, scaled_objects


def iou(a,b):
    a=np.asarray(a,dtype=float).reshape(-1,4);b=np.asarray(b,dtype=float).reshape(-1,4)
    lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(axis=2)
    area_a=np.maximum(a[:,2:]-a[:,:2],0).prod(axis=1)
    area_b=np.maximum(b[:,2:]-b[:,:2],0).prod(axis=1)
    return inter/np.maximum(area_a[:,None]+area_b[None,:]-inter,1e-9)


def match(a,b):
    overlaps=iou(a,b);eligible=overlaps>=.5
    if not eligible.size:return []
    r,c=linear_sum_assignment(-eligible.astype(float)*(1000+overlaps))
    return [(int(i),int(j)) for i,j in zip(r,c) if eligible[i,j]]


def ap50(frames):
    # One-class confidence-ranked AP, 101-point interpolated precision.
    n=sum(len(g) for g,p in frames)
    if not n:return None
    ranked=sorted(((float(row[4]),i,j) for i,(g,p) in enumerate(frames) for j,row in enumerate(p)),reverse=True)
    used=[set() for _ in frames]; tp=[]
    for _,i,j in ranked:
        g,p=frames[i];scores=iou(p[j:j+1,:4],g)[0]; candidates=[k for k,v in enumerate(scores) if v>=.5 and k not in used[i]]
        if candidates:
            k=max(candidates,key=lambda k:scores[k]);used[i].add(k);tp.append(1)
        else:tp.append(0)
    if not tp:return 0.0
    cum=np.cumsum(tp); rec=cum/n; prec=cum/np.arange(1,len(tp)+1)
    return float(np.mean([max(prec[rec>=r],default=0.) for r in np.linspace(0,1,101)])*100)


def idf1(gt_counts,pred_counts,potential):
    # Global trajectory assignment: potential matches count every co-occurring
    # GT/predicted ID pair whose IoU is >= .5; one ID can match only one ID.
    g=list(gt_counts);p=list(pred_counts);m=np.array([[potential[(a,b)] for b in p] for a in g],dtype=float).reshape(len(g),len(p))
    r,c=linear_sum_assignment(-m) if m.size else ([],[])
    idtp=int(m[r,c].sum()) if m.size else 0
    ng=sum(gt_counts.values());npred=sum(pred_counts.values())
    return dict(idtp=idtp,idfp=npred-idtp,idfn=ng-idtp,idf1_pct=200*idtp/(ng+npred) if ng+npred else None)


def crossing(history,line):
    # line endpoints in normalized image coordinates; finite segment, either direction.
    # Use bbox bottom-center and adjacent annotated frames only; once per ID.
    a,b=np.array(line,dtype=float).reshape(2,2);v=b-a
    if np.linalg.norm(v)<1e-8:raise ValueError('Zero-length count line')
    events=[]
    for ident,seq in history.items():
        last=None
        for f,point in seq:
            point=np.array(point);d=float(v[0]*(point-a)[1]-v[1]*(point-a)[0])
            if last is not None:
                pf,pp,pd=last
                if f==pf+1 and ((pd<0<=d) or (pd>0>=d)):
                    q=pp+(point-pp)*(pd/(pd-d));u=float(np.dot(q-a,v)/np.dot(v,v))
                    if 0<=u<=1:
                        events.append(dict(track_id=int(ident),source_frame=f,direction=1 if d>pd else -1));break
            last=(f,point,d)
    return events


def evaluate(args, gt, weights, name, out):
    import cv2
    from types import SimpleNamespace
    from core.detector import YOLODetector
    from core.hardware_accel import HardwareAccelerator, processing_frame
    from models.custom_modules import register_custom_modules
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.engine.results import Boxes
    register_custom_modules()
    accel=HardwareAccelerator(args.device,args.imgsz)
    detector=YOLODetector(accel,weights,warmup=False,lane_tiles=False)
    cap=cv2.VideoCapture(str(args.video));writer=None
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps<=0:
        cap.release();raise RuntimeError('Cannot read video or FPS')
    from inspect import signature
    tracker_args=SimpleNamespace(track_high_thresh=args.conf,track_low_thresh=.1,new_track_thresh=args.conf,track_buffer=30,match_thresh=.8,fuse_score=True)
    kwargs={"frame_rate":max(1,round(fps))} if "frame_rate" in signature(BYTETracker).parameters else {}
    tracker=BYTETracker(tracker_args,**kwargs)
    frames=[]; timings=[]; gt_counts=Counter(); pred_counts=Counter(); potential=Counter(); gh={};ph={};tp=fp=fn=0; decoded=0; scored=0
    out.mkdir(parents=True,exist_ok=True)
    try:
        ok,frame=cap.read()
        if not ok:raise RuntimeError('Video is empty')
        warm=processing_frame(frame)
        for _ in range(5):detector.detect(warm,conf=.001)
        accel.synchronize()
        while ok:
            f=args.first_source_frame+decoded;decoded+=1
            if f>max(gt):break
            start=perf_counter();img=processing_frame(frame);h,w=img.shape[:2]
            oh,ow=frame.shape[:2]
            # Source-size scaling first to decoded video, then to actual detector frame.
            raw=np.asarray(detector.detect(img,conf=.001),dtype=float).reshape(-1,6)
            raw=raw[np.isin(raw[:,5],args.classes)]
            # ByteTrack retains low-confidence candidates; preserve original class IDs in export.
            track_input=raw[raw[:,4]>=.1].astype(np.float32)
            tracks=np.asarray(tracker.update(Boxes(track_input,(h,w)),img))
            if tracks.size:
                if tracks.ndim!=2 or tracks.shape[1]!=8:raise RuntimeError(f'Unexpected BYTETracker result {tracks.shape}; expected xyxy,id,score,class,index')
            else:tracks=np.empty((0,8))
            accel.synchronize();latency=(perf_counter()-start)*1000
            if f in gt:
                objs=scaled_objects(gt[f],ow,oh,args.source_size)
                g=np.array([[x1*w/ow,y1*h/oh,x2*w/ow,y2*h/oh] for x1,y1,x2,y2 in (o['xyxy'] for o in objs)],dtype=float).reshape(-1,4)
                gids=[o['track_id'] for o in objs];pids=[int(x) for x in tracks[:,4]]
                pred=raw[raw[:,4]>=args.conf];n=len(match(g,pred[:,:4]));tp+=n;fp+=len(pred)-n;fn+=len(g)-n
                frames.append((g,raw.copy()));gt_counts.update(gids);pred_counts.update(pids)
                r,c=np.where(iou(g,tracks[:,:4])>=.5)
                potential.update((gids[i],pids[j]) for i,j in zip(r,c))
                for hist,ids,boxes in [(gh,gids,g),(ph,pids,tracks[:,:4])]:
                    for ident,(x1,y1,x2,y2) in zip(ids,boxes):hist.setdefault(ident,[]).append((f,((x1+x2)/2/w,y2/h)))
                timings.append(dict(source_frame=f,processing_ms=latency,gt_boxes=len(g),pred_boxes=len(pred),tracks=len(tracks)))
                scored+=1
                for box,ident in zip(g,gids):
                    x1,y1,x2,y2=map(round,box);cv2.rectangle(img,(x1,y1),(x2,y2),(0,200,0),1);cv2.putText(img,f'GT {ident}',(x1,max(12,y1-5)),0,.45,(0,200,0),1)
                for row in tracks:
                    x1,y1,x2,y2=map(round,row[:4]);cv2.rectangle(img,(x1,y1),(x2,y2),(255,100,0),2);cv2.putText(img,f'P {int(row[4])}',(x1,min(h-1,y2+13)),0,.45,(255,100,0),1)
                if args.line:
                    x1,y1,x2,y2=args.line;cv2.line(img,(round(x1*w),round(y1*h)),(round(x2*w),round(y2*h)),(0,255,255),2)
                if writer is None:
                    writer=cv2.VideoWriter(str(out/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                    if not writer.isOpened():raise RuntimeError('Cannot open output video writer')
                writer.write(img)
            if f==max(gt):break
            ok,frame=cap.read()
        if scored!=len(gt):raise RuntimeError(f'Only {scored}/{len(gt)} labeled frames scored; check frame offset and video length')
    finally:
        cap.release()
        if writer is not None:writer.release()
    t=[r['processing_ms'] for r in timings]
    result=dict(model=name,weights=str(weights) if weights else 'project COCO baseline',annotation=str(args.gt),frames=scored,first_source_frame=args.first_source_frame,classes=args.classes,conf=args.conf,tp=tp,fp=fp,fn=fn,precision_pct=100*tp/(tp+fp) if tp+fp else 0.,recall_pct=100*tp/(tp+fn) if tp+fn else None,ap50_pct=ap50(frames),**idf1(gt_counts,pred_counts,potential),mean_ms=float(np.mean(t)),p95_ms=float(np.percentile(t,95)),max_ms=float(np.max(t)),latency_scope='resize + detection at .001 + ByteTrack + device sync; excludes decode, GT evaluation, overlay and video encoding',count_error_pct=None,scope='class-agnostic on supplied labels; label coverage uncertain; not the project lane tracker')
    if args.line:
        ge,pe=crossing(gh,args.line),crossing(ph,args.line)
        result.update(gt_crossings=len(ge),pred_crossings=len(pe),count_error_pct=100*abs(len(pe)-len(ge))/len(ge) if ge else None,gt_events=ge,pred_events=pe,line=args.line,count_scope='single finite line, both directions, bottom-center, consecutive labeled frames, once per ID; not per-lane/class')
    (out/'metrics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'frames.csv').open('w',newline='',encoding='utf-8-sig') as file:
        wr=csv.DictWriter(file,fieldnames=list(timings[0]));wr.writeheader();wr.writerows(timings)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True);p.add_argument('--gt',type=Path,required=True)
    p.add_argument('--first-source-frame',type=int,required=True);p.add_argument('--alignment-confirmed',action='store_true',help='Confirm preview boxes align at beginning, middle and end')
    p.add_argument('--source-size',nargs=2,type=int);p.add_argument('--classes',nargs='+',type=int,default=[2,5,7]);p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--device',default='auto');p.add_argument('--imgsz',type=int,default=640);p.add_argument('--custom-weights',type=Path)
    p.add_argument('--line',nargs=4,type=float,metavar=('X1','Y1','X2','Y2'));p.add_argument('--output',type=Path,default=Path('reports/aicc22'))
    args=p.parse_args()
    if not args.alignment_confirmed:p.error('Run prepare_real_dataset preview and check it first; then add --alignment-confirmed')
    if not .1<args.conf<=1:p.error('--conf must be >.1 and <=1')
    if args.line and (not all(0<=v<=1 for v in args.line) or args.line[:2]==args.line[2:]):p.error('Provide distinct normalized line endpoints')
    if args.custom_weights and (not args.custom_weights.is_file() or 'UNTRAINED' in args.custom_weights.name.upper()):p.error('Provide actual trained checkpoint')
    gt=load_annotations(args.gt)
    if args.first_source_frame>min(gt):p.error('Video starts after labeled frames')
    print(json.dumps(audit(gt),indent=2))
    models=[('YOLOv8n',None)]
    if args.custom_weights:models.append(('BiFPN-CBAM',args.custom_weights))
    results=[evaluate(args,gt,w,n,args.output/n) for n,w in models]
    (args.output/'comparison.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(results,indent=2,ensure_ascii=False))

if __name__=='__main__':
    from multiprocessing import freeze_support
    freeze_support();main()
