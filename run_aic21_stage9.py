"""Stage 9: recognize camera by imagery, then count known-scene MOIs.
Run at project root. --audit / --cached reuse Stage 1; --video runs existing detector.
"""
import argparse,csv,gzip,json,math,time
from collections import defaultdict,Counter
from pathlib import Path
import cv2,numpy as np
from core.scene_moi import SceneLibrary, count_tracks, overlay, COLORS
from utils.match_aic21_moi import Source


def save_json(path,v):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csv_write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r)) or ['track_id','status']
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def write_image(path,img):
    ok,buf=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,90]);
    if not ok:raise RuntimeError('Image encode failed')
    path.write_bytes(buf.tobytes())

def keyframes(path):
    cap=cv2.VideoCapture(str(path));frames=[]
    try:
        if not cap.isOpened():raise RuntimeError(f'Cannot open {path}')
        fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps<=0:raise RuntimeError('Invalid FPS')
        for i in sorted(set(min(max(0,n-1),round(t*fps)) for t in (0,1,3))):
            cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,im=cap.read()
            if ok:frames.append(im)
    finally:cap.release()
    if not frames:raise RuntimeError('Cannot read video keyframes')
    if any(x.shape!=frames[0].shape for x in frames):raise RuntimeError('Changing frame geometry')
    return frames

def extract(path,args):
    # Same Stage 1 detector and tracker, no use of filename/camera metadata.
    from configs import get_tracker_config
    from core.detector import YOLODetector
    from core.hardware_accel import HardwareAccelerator,processing_frame
    from utils.prepare_aic21_dataset import new_bytetrack,update_bytetrack,track_features,SAMPLE_FIELDS
    preset=getattr(args,'tracker_preset','baseline') or 'baseline'
    tcfg=get_tracker_config(preset)
    det_conf=min(tcfg['det_conf'],tcfg['track_low_thresh'])
    cap=cv2.VideoCapture(str(path));fps=float(cap.get(cv2.CAP_PROP_FPS));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));acc=HardwareAccelerator(args.device,args.imgsz);det=YOLODetector(acc,args.weights,warmup=False,lane_tiles=False)
    tracker=(new_bytetrack(fps,tcfg['track_high_thresh'],tcfg['track_low_thresh'])
             if preset=='baseline'
             else new_bytetrack(fps,tcfg['track_high_thresh'],tcfg['track_low_thresh'],preset=preset))
    rows=defaultdict(list);i=0;size=None;start=time.perf_counter()
    try:
        if not cap.isOpened() or fps<=0:raise RuntimeError('Invalid video')
        while not args.seconds or i<round(args.seconds*fps):
            ok,frame=cap.read()
            if not ok:break
            h,w=frame.shape[:2]
            if size is None:size=(w,h)
            elif size!=(w,h):raise RuntimeError('Changing frame geometry')
            frame=processing_frame(frame,max_width=1920);h,w=frame.shape[:2]
            if i==0:
                for _ in range(5):det.detect(frame,conf=det_conf)
                acc.synchronize()
            pred=update_bytetrack(tracker,det.detect(frame,conf=det_conf),frame)
            ids=set()
            for x1,y1,x2,y2,tid,conf,cls in pred[:,:7]:
                if not np.isfinite([x1,y1,x2,y2,tid,conf,cls]).all() or int(cls) not in (2,5,7):continue
                tid=int(tid);coords=np.clip([x1/w,y1/h,x2/w,y2/h],0,1)
                if coords[2]<=coords[0] or coords[3]<=coords[1]:continue
                if tid in ids:raise RuntimeError('Duplicate ID in frame')
                ids.add(tid);rows[tid].append((i,*map(float,coords),float(conf),int(cls)))
            i+=1
            if i%500==0:print(f'{i}/{n} frames',flush=True)
        acc.synchronize()
    finally:cap.release()
    if not i:raise RuntimeError('No decoded frames')
    target=min(n,round(args.seconds*fps)) if args.seconds and n>0 else n
    nominal_diff=i-n if n>0 else 0
    decode_state=(
        f'自然 EOF：实际解码 {i} 帧，目标 {target} 帧 / 标称 {n} 帧（差 {nominal_diff:+d} 帧）'
        if target>0 and i<target
        else (f'完成解码 {i} 帧（标称 {n} 帧，差 {nominal_diff:+d} 帧）' if n>0 and i!=n else f'完成解码 {i} 帧')
    )
    if target>0 and i<target:
        print(f'[EOF] {decode_state}',flush=True)
    return dict(metadata=dict(video=path.name,original_size=list(size),fps=fps,nominal_frames=n,target_frames=target,processed_frames=i,frame_count_diff=nominal_diff,decode_state=decode_state,model=det.name,hardware=acc.info(),elapsed_seconds=time.perf_counter()-start),sample_fields=SAMPLE_FIELDS,tracks=[track_features(tid,seq,fps,*size,12,.035,1.) for tid,seq in sorted(rows.items())])

def render_video(path,out,data,roi,routes,events):
    # Offline replay only: no use of future turn classification before event.
    fields=data['sample_fields'];idx=[fields.index(k) for k in ['frame_index','x1','y1','x2','y2','anchor_x','anchor_y']];per=defaultdict(list)
    for t in data['tracks']:
        for row in t['samples']:
            v=[row[j] for j in idx];per[int(v[0])].append((t['track_id'],v[1:]))
    confirmed={r['track_id']:r for r in events};counts=Counter();at=defaultdict(list)
    for e in events:at[e['event_frame']].append(e)
    cap=cv2.VideoCapture(str(path));writer=None;prev={};n=data['metadata']['processed_frames']
    try:
        for i in range(n):
            ok,im=cap.read()
            if not ok:raise RuntimeError('Replay decode failed')
            h,w=im.shape[:2];im=cv2.resize(im,(min(w,1280),round(h*min(w,1280)/w)));h,w=im.shape[:2];d=np.array([w,h]);im=overlay(im,roi,routes)
            for e in at[i]:counts[e['movement']]+=1
            for tid,v in per[i]:
                xy=np.array(v[:4]).reshape(2,2);a,b=np.rint(xy*d).astype(int);p=np.rint(np.array(v[4:])*d).astype(int);e=confirmed.get(tid);known=e is not None and i>=e['event_frame'];col=COLORS[e['movement']] if known else (60,240,135);cv2.rectangle(im,tuple(a),tuple(b),col,1);cv2.putText(im,f'#{tid}'+(f" {e['movement']}" if known else ''),(a[0],max(12,a[1]-5)),0,.43,col,1,cv2.LINE_AA)
                if tid in prev:
                    v=p-prev[tid];l=np.linalg.norm(v)
                    if l>=1:cv2.arrowedLine(im,tuple(p),tuple(np.rint(p+v/l*22).astype(int)),col,2,cv2.LINE_AA,tipLength=.35)
                prev[tid]=p
            cv2.rectangle(im,(0,0),(420,32),(15,15,15),-1);cv2.putText(im,f"L {counts['left']}  S {counts['straight']}  R {counts['right']}",(10,22),0,.65,(255,255,255),2,cv2.LINE_AA)
            if writer is None:
                writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*'mp4v'),data['metadata']['fps'],(w,h))
                if not writer.isOpened():raise RuntimeError('Cannot write MP4')
            writer.write(im)
    finally:
        cap.release()
        if writer is not None:writer.release()

def evaluate(lib,recognition,im,data,out,args):
    out.mkdir(parents=True,exist_ok=True);save_json(out/'recognition.json',recognition)
    if recognition['status']!='recognized':return dict(status='unknown',reason=recognition['reason'])
    meta=data['metadata'];w,h=meta['original_size'];roi,routes=lib.calibrated(recognition,w/h);end=round(args.seconds*meta['fps']) if args.seconds else None
    rows,events,stats=count_tracks(data,roi,routes,end,policy=args.match_policy);csv_write(out/'tracks.csv',rows);csv_write(out/'events.csv',events);write_image(out/'scene_preview.jpg',overlay(im,roi,routes))
    extra=dict(decoded_frames=meta.get('processed_frames'),nominal_frames=meta.get('nominal_frames'),frame_count_diff=meta.get('frame_count_diff'),decode_state=meta.get('decode_state'))
    report=dict(scene_status='recognized',camera=recognition['camera'],match_policy=args.match_policy,**{k:v for k,v in extra.items() if v is not None},**stats,scope='Known-scene digitized MOI; approximate ROI exits; counts are predictions, not official score. Ramps excluded. No physical lane IDs.')
    save_json(out/'metrics.json',report);return report

def main():
    p=argparse.ArgumentParser(description=__doc__);group=p.add_mutually_exclusive_group(required=True);group.add_argument('--audit',action='store_true');group.add_argument('--cached',nargs='+');group.add_argument('--video',type=Path)
    p.add_argument('--dataset',type=Path,default=Path('data/AIC21_Track1_Vehicle_Counting'));p.add_argument('--input',type=Path,default=Path('data/aic21_processed/stage1'));p.add_argument('--config',type=Path,default=Path('configs/aic21_scene_library.json'));p.add_argument('--output',type=Path,default=Path('reports/aic21_stage9'));p.add_argument('--device',default='cuda:0');p.add_argument('--imgsz',type=int,default=640);p.add_argument('--weights');p.add_argument('--tracker-preset',default='baseline');p.add_argument('--seconds',type=float,default=0);p.add_argument('--match-policy',choices=['strict','corridor'],default='strict',help='corridor: experimental wider matcher after strict no-match');p.add_argument('--recognize-only',action='store_true');p.add_argument('--render',action='store_true');a=p.parse_args()
    if a.seconds<0:p.error('seconds must be nonnegative')
    if a.render and (not a.video or a.recognize_only):p.error('--render requires video inference')
    cv2.setNumThreads(2);lib=SceneLibrary(a.config,a.dataset/'screen_shot_with_roi_and_movement');a.output.mkdir(parents=True,exist_ok=True)
    if a.video:
        frames=keyframes(a.video);r=lib.recognize(frames);save_json(a.output/'recognition.json',r);print({k:v for k,v in r.items() if k not in ('frames','candidates')},flush=True)
        if r['status']!='recognized':print('Unknown scene: no counting.');return
        h,w=frames[0].shape[:2];roi,routes=lib.calibrated(r,w/h);write_image(a.output/'scene_preview.jpg',overlay(frames[0],roi,routes))
        if a.recognize_only:return
        d=extract(a.video,a);report=evaluate(lib,r,frames[0],d,a.output,a)
        if a.render:
            _,events,_=count_tracks(d,roi,routes,policy=a.match_policy);render_video(a.video,a.output/'comparison.mp4',d,roi,routes,events)
        print(json.dumps(report,ensure_ascii=False,indent=2));return
    source=Source(a.input)
    try:
        manifest=json.loads(source.read('dataset_manifest.json'));summary=[]
        for v in manifest['videos']:
            stem=Path(v['video']).stem
            if a.cached and stem not in a.cached and v['video'] not in a.cached:continue
            im=cv2.imdecode(np.frombuffer(source.read(f'previews/{stem}.jpg'),np.uint8),1);r=lib.recognize([im],min_agree=1)
            result=dict(video=v['video'],expected_camera=v['camera'],status=r['status'],predicted_camera=r.get('camera'),correct=r.get('camera')==v['camera'],inliers=r.get('inliers'),shift=r.get('shift'),reason=r.get('reason'))
            if a.cached and r['status']=='recognized' and not a.recognize_only:
                data=json.loads(gzip.decompress(source.read(f'trajectories/{stem}.json.gz')));rep=evaluate(lib,r,im,data,a.output/stem,a);result.update(total=rep['total'],**{c:sum(rep['counts'][c].values()) for c in ('left','straight','right')})
            summary.append(result);print(result,flush=True)
        if not summary:raise ValueError('No selected cached videos')
        csv_write(a.output/'summary.csv',summary);save_json(a.output/'summary.json',dict(scope='Known-camera recognition against official screenshots. Cached previews contain trajectory and ROI overlays; not raw-video validation or independent counting GT.',recognized=sum(s['status']=='recognized' for s in summary),correct=sum(s['correct'] for s in summary),total=len(summary),videos=summary))
    finally:source.close()
if __name__=='__main__':main()
