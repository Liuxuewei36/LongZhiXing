"""Stage 1: extract AIC21 vehicle tracks with the existing project YOLO detector.
No movement labels, no manual lane calibration, no training. Run from project root.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import inspect
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = 1
SAMPLE_FIELDS = ['frame_index','x1','y1','x2','y2','confidence','coco_class_id',
                 'anchor_x','anchor_y','image_speed_diag_per_s','image_heading_rad']
# Preserve the existing COCO vehicle IDs. This is NOT official AIC21 class GT.
VEHICLE_IDS = (2, 5, 7)


def rooted(path):
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def atomic_gzip_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with gzip.open(tmp, 'wt', encoding='utf-8', compresslevel=4) as f:
        json.dump(value, f, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    tmp.replace(path)


def camera_id(filename):
    m = re.fullmatch(r'cam_(\d+)(?:_[a-zA-Z0-9_-]+)?\.mp4', filename, flags=re.I)
    if not m:
        raise ValueError(f'Unexpected AIC21 video name: {filename}')
    return int(m.group(1))


def read_text(path):
    try:
        return path.read_text(
            encoding="utf-8"
        ).removeprefix("\ufeff")
    except UnicodeDecodeError:
        with path.open("r", encoding="cp1252") as f:
            return f.read()


def read_roi(path):
    points = []
    for line in read_text(path).splitlines():
        if not line.strip():
            continue
        vals = re.split(r'[,\s]+', line.strip())
        if len(vals) != 2:
            raise ValueError(f'Invalid ROI vertex: {path}: {line}')
        p = [float(v) for v in vals]
        if not all(math.isfinite(v) for v in p):
            raise ValueError(f'Non-finite ROI vertex: {path}')
        points.append(p)
    if len(points) < 3:
        raise ValueError(f'ROI must have at least three vertices: {path}')
    return points


def inventory(dataset, val_cameras=(4,10,18), test_cameras=(5,15,20)):
    """Use official video IDs and expected frame counts, not recursive unrelated MP4s."""
    video_dir = dataset / 'Dataset_A'
    ids_path = video_dir / 'list_video_id.txt'
    stats_path = video_dir / 'datasetA_vid_stats.txt'
    classes_path = video_dir / 'list_class_id.txt'
    for p in (ids_path, stats_path, classes_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    ids = {}
    for line in read_text(ids_path).splitlines():
        if not line.strip(): continue
        vid, name = line.split(maxsplit=1)
        if name in ids or int(vid) in ids.values():
            raise ValueError('Duplicate official video ID or name')
        ids[name] = int(vid)
    stats = {}
    for line in read_text(stats_path).splitlines():
        if not line.strip() or line.lower().startswith('vid_name'): continue
        name, fps, n = line.split()
        if name in stats: raise ValueError(f'Duplicate stats: {name}')
        rate, count = float(Fraction(fps)), int(n)
        if rate <= 0 or count <= 0: raise ValueError(f'Invalid stats: {line}')
        stats[name] = (rate, count)
    if set(ids) != set(stats):
        raise ValueError('Official video ID list and video stats disagree')
    cameras = {camera_id(name) for name in ids}
    val, test = set(val_cameras), set(test_cameras)
    if val & test or not (val | test) <= cameras or not cameras-(val|test):
        raise ValueError('Invalid camera-disjoint split')
    missing = [name for name in ids if not (video_dir/name).is_file()]
    if missing:
        raise FileNotFoundError('Missing official videos: ' + ', '.join(missing))
    scene = {}
    for c in sorted(cameras):
        stem = f'cam_{c}'
        roi = dataset/'ROIs'/f'{stem}.txt'
        desc = dataset/'movement_description'/f'{stem}.txt'
        images = sorted(p for p in (dataset/'screen_shot_with_roi_and_movement').glob(stem+'.*')
                        if p.suffix.lower() in ('.jpg','.jpeg','.png'))
        roi_error = None
        try:
            roi_points = read_roi(roi) if roi.is_file() else None
        except (ValueError, UnicodeError) as exc:
            roi_points = None
            roi_error = str(exc)
        scene[c] = dict(camera=c, split='test' if c in test else 'val' if c in val else 'train',
                        roi_file=str(roi.relative_to(dataset)) if roi.is_file() else None,
                        roi_pixels=roi_points, roi_parse_error=roi_error,
                        movement_description=read_text(desc).strip() if desc.is_file() else None,
                        movement_description_file=str(desc.relative_to(dataset)) if desc.is_file() else None,
                        screenshot=str(images[0].relative_to(dataset)) if images else None)
    videos = []
    for name, vid in sorted(ids.items(), key=lambda x:x[1]):
        c = camera_id(name); p = video_dir/name; fps, n = stats[name]
        videos.append(dict(video_id=vid, video=name, camera=c, split=scene[c]['split'],
                           fps=fps, expected_frames=n, size_bytes=p.stat().st_size,
                           path=str(p.relative_to(dataset))))
    return dict(schema_version=SCHEMA, dataset_root=str(dataset),
                official_class_description=read_text(classes_path).strip(),
                cameras=list(scene.values()), videos=videos,
                total_videos=len(videos), total_frames=sum(v['expected_frames'] for v in videos),
                total_hours=sum(v['expected_frames']/v['fps'] for v in videos)/3600,
                split_cameras={s:sorted(c for c in cameras if scene[c]['split']==s) for s in ('train','val','test')},
                split_note='Provisional camera-disjoint split; cam_5 is reserved for its official count example. Recheck movement coverage before training. No labels have been inferred.')


def weight_sha256(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20), b''):
            sha.update(block)
    return sha.hexdigest()


def track_features(tid, rows, fps, w, h, min_points, min_travel, max_gap_seconds):
    """All rows retained; quality flag is only a proposal for later clustering."""
    diag = math.hypot(w,h)
    previous = None
    samples = []
    path_len = 0.
    max_gap = 0
    votes = Counter()
    confidences = []
    for f,x1,y1,x2,y2,conf,cls in rows:
        ax, ay = (x1+x2)/2, y2
        speed = heading = None
        if previous is not None:
            pf,px,py = previous
            gap = f-pf
            if gap <= 0: raise ValueError(f'Non-increasing observations for ID {tid}')
            dx,dy = (ax-px)*w,(ay-py)*h
            length = math.hypot(dx,dy)/diag
            path_len += length
            max_gap = max(max_gap,gap)
            speed = length*fps/gap
            heading = math.atan2(dy,dx) if length>1e-8 else None
        samples.append([int(f),round(x1,6),round(y1,6),round(x2,6),round(y2,6),round(conf,5),int(cls),
                        round(ax,6),round(ay,6),round(speed,6) if speed is not None else None,
                        round(heading,6) if heading is not None else None])
        previous = f,ax,ay
        votes[cls] += max(0.,conf)
        confidences.append(conf)
    first,last = samples[0],samples[-1]
    displacement=math.hypot((last[7]-first[7])*w,(last[8]-first[8])*h)/diag
    flags=[]
    if len(rows)<min_points: flags.append('short_track')
    if displacement<min_travel: flags.append('small_net_displacement')
    if max_gap/fps>max_gap_seconds: flags.append('large_temporal_gap')
    cls=int(votes.most_common(1)[0][0])
    return dict(track_id=int(tid), observations=len(rows), first_frame=int(first[0]),last_frame=int(last[0]),
                duration_s=round((last[0]-first[0])/fps,3), path_length_diag=round(path_len,6),
                net_displacement_diag=round(displacement,6), max_gap_frames=int(max_gap),
                mean_confidence=round(sum(confidences)/len(confidences),5), coco_class_id=cls,
                vehicle_class_prediction='Car' if cls in (2,5) else 'Truck',
                candidate_for_clustering=not flags, quality_flags=flags, samples=samples)


def new_bytetrack(fps, high=None, low=None, *, preset="baseline", overrides=None):
    from configs import get_tracker_config
    from ultralytics.trackers.byte_tracker import BYTETracker

    merged_overrides = dict(overrides or {})
    if high is not None:
        merged_overrides.setdefault("track_high_thresh", float(high))
        if "new_track_thresh" not in (overrides or {}):
            merged_overrides["new_track_thresh"] = float(high)
    if low is not None:
        merged_overrides.setdefault("track_low_thresh", float(low))
    tcfg = get_tracker_config(preset, merged_overrides or None)
    args = SimpleNamespace(
        track_high_thresh=tcfg["track_high_thresh"],
        track_low_thresh=tcfg["track_low_thresh"],
        new_track_thresh=tcfg["new_track_thresh"],
        track_buffer=tcfg["track_buffer"],
        match_thresh=tcfg["match_thresh"],
        fuse_score=tcfg["fuse_score"],
    )
    kwargs = {'frame_rate': max(1, round(fps))} if 'frame_rate' in inspect.signature(BYTETracker).parameters else {}
    tracker = BYTETracker(args, **kwargs)
    return tracker


def update_bytetrack(tracker, detections, frame):
    import numpy as np
    from ultralytics.engine.results import Boxes
    det=np.asarray(detections,dtype=np.float32).reshape(-1,6)
    det=det[np.isin(det[:,5], VEHICLE_IDS)]
    # Use the low threshold for detector candidates; ByteTrack owns high/low association.
    raw=np.asarray(tracker.update(Boxes(det, frame.shape[:2]), frame))
    if raw.size==0: return np.empty((0,8),dtype=float)
    if raw.ndim!=2 or raw.shape[1]!=8:
        raise RuntimeError(f'Unexpected ByteTrack output {raw.shape}; expected xyxy, id, score, class, index (Ultralytics 8.3.x)')
    return raw


def write_preview(path, first, tracks, roi, original_size, title, max_tracks=250):
    import cv2
    import numpy as np
    image=first.copy(); h,w=image.shape[:2]
    eligible=[t for t in tracks if t['candidate_for_clustering']]
    if len(eligible)>max_tracks:
        eligible=[eligible[i] for i in np.linspace(0,len(eligible)-1,max_tracks,dtype=int)]
    overlay=image.copy()
    for t in eligible:
        # Distinct deterministic colors, NOT movement classes.
        hue=(int(t['track_id'])*47)%180
        color=tuple(int(x) for x in cv2.cvtColor(np.uint8([[[hue,200,245]]]),cv2.COLOR_HSV2BGR)[0,0])
        arr=np.array([[round(p[7]*w),round(p[8]*h)] for p in t['samples']],np.int32)
        if len(arr)>1:
            cv2.polylines(overlay,[arr],False,color,2,cv2.LINE_AA)
            cv2.circle(overlay,tuple(arr[-1]),3,color,-1,cv2.LINE_AA)
    image=cv2.addWeighted(image,.30,overlay,.70,0)
    if roi:
        ow,oh=original_size
        arr=np.rint(np.asarray(roi)*[w/ow,h/oh]).astype(np.int32)
        cv2.polylines(image,[arr],True,(0,220,255),2,cv2.LINE_AA)
    cv2.rectangle(image,(0,0),(min(w-1,730),65),(18,22,30),-1)
    cv2.putText(image,title,(12,24),cv2.FONT_HERSHEY_SIMPLEX,.60,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(image,f'Tracks shown: {len(eligible)} | colors = track IDs, not turn labels',(12,49),cv2.FONT_HERSHEY_SIMPLEX,.48,(230,230,230),1,cv2.LINE_AA)
    ok,encoded=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,92])
    if not ok: raise RuntimeError('Cannot encode preview')
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_bytes(encoded.tobytes());tmp.replace(path)


def extract_video(dataset, video, scene, output, args, detector, accel, signature, *, tracker_factory=new_bytetrack, track_update=update_bytetrack, resize=None):
    import cv2
    import numpy as np
    if resize is None:
        from core.hardware_accel import processing_frame
        resize=processing_frame
    stem=Path(video['video']).stem
    out=output/'trajectories'/f'{stem}.json.gz'
    preview=output/'previews'/f'{stem}.jpg'
    meta_path=output/'video_summaries'/f'{stem}.json'
    video_path=dataset/video['path']
    source_stamp=dict(size_bytes=video_path.stat().st_size,mtime_ns=video_path.stat().st_mtime_ns)
    target=min(video['expected_frames'],args.max_frames) if args.max_frames else video['expected_frames']
    if meta_path.exists() and out.exists() and preview.exists() and not args.overwrite:
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        if (meta.get('signature')==signature and meta.get('source_stamp')==source_stamp and
                meta.get('processed_frames')==target and meta.get('split')==video['split']):
            print(f'[SKIP] {stem}: matching completed result',flush=True)
            return meta
        raise RuntimeError(f'{stem}: existing result has different source/settings/split. Use a new --output or --overwrite.')
    # Remove commit marker first, so interruption cannot be treated as a completed run.
    meta_path.unlink(missing_ok=True)
    cap=cv2.VideoCapture(str(video_path))
    rows=defaultdict(list); n=0; first=None; original_size=None; processed_size=None
    fps=video['fps']; start=time.perf_counter()
    try:
        if not cap.isOpened(): raise RuntimeError(f'Cannot open {video_path}')
        observed_fps=float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(observed_fps) or abs(observed_fps-fps)>max(.05,fps*.005):
            raise RuntimeError(f'FPS mismatch: official={fps}, decoded={observed_fps}')
        preset=getattr(args,'tracker_preset','baseline') or 'baseline'
        det_conf=getattr(args,'det_conf',None)
        if det_conf is None: det_conf=args.track_low
        tracker=(tracker_factory(fps,args.track_high,args.track_low,preset=preset)
                 if tracker_factory is new_bytetrack and preset!='baseline'
                 else tracker_factory(fps,args.track_high,args.track_low))
        while n<target:
            ok,frame=cap.read()
            if not ok: break
            oh,ow=frame.shape[:2]
            frame=resize(frame,max_width=args.max_width)
            h,w=frame.shape[:2]
            if first is None:
                first=frame.copy();original_size=(ow,oh);processed_size=(w,h)
                # Warm up this image shape without changing tracking state.
                for _ in range(args.warmup): detector.detect(frame,conf=det_conf)
                accel.synchronize()
            elif (ow,oh)!=original_size or (w,h)!=processed_size:
                raise RuntimeError('Frame geometry changed within video')
            detections=detector.detect(frame,conf=det_conf)
            tracks=track_update(tracker,detections,frame)
            frame_ids=set()
            for row in tracks:
                x1,y1,x2,y2,tid,conf,cls=map(float,row[:7])
                if not all(math.isfinite(v) for v in (x1,y1,x2,y2,tid,conf,cls)):
                    continue
                tid,cls=int(tid),int(cls)
                if cls not in VEHICLE_IDS: continue
                if tid in frame_ids: raise RuntimeError(f'Duplicate ID {tid} at frame {n}')
                coords=np.clip([x1/w,y1/h,x2/w,y2/h],0.,1.)
                if coords[2]<=coords[0] or coords[3]<=coords[1]: continue
                rows[tid].append((n,*map(float,coords),conf,cls));frame_ids.add(tid)
            n+=1
            if n%args.progress_every==0 or n==target:
                elapsed=max(time.perf_counter()-start,1e-6)
                print(f'  {stem}: {n}/{target} frames | {len(rows)} track IDs | {n/elapsed:.1f} frames/s',flush=True)
        if n!=target or first is None:
            raise RuntimeError(f'Decoded {n}/{target} frames; check video file')
        if not args.max_frames or target==video['expected_frames']:
            extra,_=cap.read()
            if extra: raise RuntimeError('Decoded video has more frames than official metadata')
        accel.synchronize()
    finally:
        cap.release()
    elapsed=time.perf_counter()-start
    ow,oh=original_size
    records=[track_features(tid,seq,fps,ow,oh,args.min_points,args.min_travel,args.max_gap_seconds)
             for tid,seq in sorted(rows.items())]
    candidate_count=sum(t['candidate_for_clustering'] for t in records)
    meta=dict(**video, signature=signature, source_stamp=source_stamp,
              original_size=list(original_size), processed_size=list(processed_size),
              processed_frames=n, full_video=n==video['expected_frames'],
              track_ids=len(records), candidate_tracks=candidate_count,
              observations=sum(t['observations'] for t in records),
              elapsed_seconds=round(elapsed,3), extraction_fps=round(n/max(elapsed,1e-6),3),
              model=detector.name, hardware=accel.info(),
              trajectory_file=str(out.relative_to(output)), preview_file=str(preview.relative_to(output)),
              quality_flags=dict(Counter(f for t in records for f in t['quality_flags'])))
    payload=dict(schema_version=SCHEMA, metadata=meta, sample_fields=SAMPLE_FIELDS,
                 coordinate_system='bbox and bottom-center normalized to original frame (no crop); image y down',
                 heading='atan2(dy,dx) in image coordinates; speed = image diagonal lengths per second, not physical speed',
                 frame_numbering='zero-based decoded frame; time_s = frame_index / fps',
                 class_scope='COCO 2/5/7, predicted class vote; Car=2 or 5, Truck=7, not official GT',
                 movement_label_status='unlabeled; no MOI, turn, or physical lane label inferred',
                 official_scene_metadata=scene, tracks=records)
    atomic_gzip_json(out,payload)
    write_preview(preview,first,records,scene['roi_pixels'],original_size,stem)
    atomic_json(meta_path,meta) # final commit marker
    return meta


def write_summary(output, selected, results, failures):
    fields=['video','video_id','camera','split','fps','expected_frames','processed_frames','full_video',
            'track_ids','candidate_tracks','observations','elapsed_seconds','extraction_fps','model','trajectory_file','preview_file']
    path=output/'summary.csv';tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(results)
    tmp.replace(path)
    report=dict(selected_videos=len(selected), completed_videos=len(results), failures=failures,
                frames=sum(r['processed_frames'] for r in results),
                tracks=sum(r['track_ids'] for r in results), candidate_tracks=sum(r['candidate_tracks'] for r in results),
                results=results, scope='Predicted tracks, not unique physical vehicles or count/turn GT.')
    atomic_json(output/'extraction_report.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default='data/AIC21_Track1_Vehicle_Counting')
    p.add_argument('--output',default='data/aic21_processed/stage1')
    p.add_argument('--scan-only',action='store_true',help='Check official list and create manifest; no model imports')
    p.add_argument('--videos',nargs='+',help='Exact stems/file names, e.g. cam_10 cam_1_rain')
    p.add_argument('--split',choices=['all','train','val','test'],default='all')
    p.add_argument('--val-cameras',nargs='+',type=int,default=[4,10,18]);p.add_argument('--test-cameras',nargs='+',type=int,default=[5,15,20])
    p.add_argument('--weights',help='Local .pt file; default uses project COCO baseline')
    p.add_argument('--device',default='cuda:0');p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--max-width',type=int,default=1920,help='Preserve frames up to this width, no crop')
    p.add_argument('--tracker-preset',default='baseline',help='Centralized tracker preset from configs.TRACKER_PRESETS')
    p.add_argument('--track-high',type=float,default=None);p.add_argument('--track-low',type=float,default=None)
    p.add_argument('--min-points',type=int,default=12);p.add_argument('--min-travel',type=float,default=.035)
    p.add_argument('--max-gap-seconds',type=float,default=1.0)
    p.add_argument('--max-frames',type=int,default=0,help='Smoke test only: limit each selected video; 0=full')
    p.add_argument('--warmup',type=int,default=5);p.add_argument('--progress-every',type=int,default=500)
    p.add_argument('--overwrite',action='store_true',help='Recompute videos under the same extraction settings');p.add_argument('--keep-going',action='store_true')
    args=p.parse_args()
    from configs import get_tracker_config
    tcfg=get_tracker_config(args.tracker_preset)
    if args.track_high is None: args.track_high=tcfg['track_high_thresh']
    if args.track_low is None: args.track_low=tcfg['track_low_thresh']
    args.det_conf=min(tcfg['det_conf'],args.track_low)
    if (not 0<args.track_low<args.track_high<=1 or min(args.imgsz,args.max_width,args.min_points,args.progress_every)<=0
            or args.max_frames<0 or args.warmup<0 or args.min_travel<0 or args.max_gap_seconds<=0): p.error('Invalid numeric settings')
    dataset,output=rooted(args.dataset),rooted(args.output)
    output.mkdir(parents=True,exist_ok=True)
    manifest=inventory(dataset,args.val_cameras,args.test_cameras)
    # The manifest includes all cameras but split-specific downstream scripts must not access held-out metadata for model inputs.
    manifest_path=output/'dataset_manifest.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous.get('split_cameras')!=manifest['split_cameras']:
            p.error('This output directory uses a different camera split; choose a new --output')
    atomic_json(manifest_path,manifest)
    print(json.dumps({k:manifest[k] for k in ['total_videos','total_frames','total_hours','split_cameras']},ensure_ascii=False,indent=2),flush=True)
    warnings=[]
    for s in manifest['cameras']:
        if not s['roi_file'] or not s['movement_description_file'] or not s['screenshot']:
            warnings.append(f"cam_{s['camera']}: missing ROI/description/screenshot")
        if s['roi_parse_error']:
            warnings.append(s['roi_parse_error'])
    if warnings: print('\n'.join(warnings),flush=True)
    if args.scan_only: return 0
    selected=[v for v in manifest['videos'] if args.split=='all' or v['split']==args.split]
    if args.videos:
        names={Path(n).stem for n in args.videos};available={Path(v['video']).stem for v in selected}
        if names-available: p.error('Unknown or excluded video stems: '+', '.join(sorted(names-available)))
        selected=[v for v in selected if Path(v['video']).stem in names]
    if not selected: p.error('No selected videos')
    import torch, cv2, ultralytics
    from core.detector import YOLODetector, baseline_weights
    from core.hardware_accel import HardwareAccelerator
    weights=rooted(args.weights) if args.weights else Path(baseline_weights())
    if not weights.is_file() or weights.suffix.lower()!='.pt' or 'UNTRAINED' in weights.name.upper(): p.error('Provide a trained local .pt weight file')
    accel=HardwareAccelerator(args.device,args.imgsz)
    detector=YOLODetector(accel,weights,warmup=False,lane_tiles=False)
    settings=dict(schema_version=SCHEMA,weights_name=weights.name,weights_sha256=weight_sha256(weights),
                  hardware_device=accel.config.device,half=accel.config.half,torch_version=str(torch.__version__),
                  ultralytics_version=ultralytics.__version__,opencv_version=cv2.__version__,
                  imgsz=accel.config.imgsz,max_width=args.max_width,classes=list(VEHICLE_IDS),
                  track_high=args.track_high,track_low=args.track_low,track_buffer=30,match_thresh=.8,
                  min_points=args.min_points,min_travel=args.min_travel,max_gap_seconds=args.max_gap_seconds,
                  max_frames=args.max_frames, warmup=args.warmup)
    signature=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    settings_path=output/'extraction_settings.json'
    if settings_path.exists():
        old=json.loads(settings_path.read_text(encoding='utf-8'))
        if old.get('signature')!=signature:
            p.error('This output directory contains another extraction setup; use a new --output')
    atomic_json(settings_path,dict(signature=signature,**settings))
    scenes={s['camera']:s for s in manifest['cameras']};results=[];failures=[]
    print(f'Using {accel.config.device} / FP{"16" if accel.config.half else "32"} / {detector.name}',flush=True)
    for i,v in enumerate(selected,1):
        print(f'[{i}/{len(selected)}] {v["video"]} ({v["split"]})',flush=True)
        try:
            meta=extract_video(dataset,v,scenes[v['camera']],output,args,detector,accel,signature)
            results.append(meta)
        except KeyboardInterrupt:
            write_summary(output,selected,results,failures)
            raise
        except Exception as exc:
            failures.append({'video':v['video'],'error':f'{type(exc).__name__}: {exc}'})
            print('[ERROR]',failures[-1],file=sys.stderr,flush=True)
            if not args.keep_going:
                write_summary(output,selected,results,failures)
                raise
        write_summary(output,selected,results,failures)
    report=write_summary(output,selected,results,failures)
    print(json.dumps({k:report[k] for k in ['selected_videos','completed_videos','frames','tracks','candidate_tracks','failures']},ensure_ascii=False,indent=2),flush=True)
    return 1 if failures else 0


if __name__=='__main__':
    from multiprocessing import freeze_support
    freeze_support()
    raise SystemExit(main())
