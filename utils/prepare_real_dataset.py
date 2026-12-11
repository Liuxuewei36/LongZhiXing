"""AICC22-Custom annotation adapter. Coordinates are source-frame pixel xywh."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import math


def load_annotations(path):
    path = Path(path)
    rows = defaultdict(list)
    seen = set()
    def add(frame, ident, box):
        frame, ident = int(frame), int(ident)
        x, y, w, h = map(float, box)
        if not all(map(math.isfinite, (x,y,w,h))) or min(x,y) < 0 or min(w,h) <= 0:
            raise ValueError(f'Invalid box: {frame}, {ident}, {box}')
        if (frame, ident) in seen:
            raise ValueError(f'Duplicate frame/ID: {frame}, {ident}')
        seen.add((frame,ident))
        rows[frame].append(dict(track_id=ident, xyxy=[x,y,x+w,y+h]))
    if path.suffix.lower()=='.json':
        for ident, track in json.loads(path.read_text(encoding="utf-8").removeprefix("\ufeff")).items():
            if len(track['frames']) != len(track['boxes']):
                raise ValueError(f'Mismatched frames/boxes: {ident}')
            for frame, box in zip(track['frames'],track['boxes']):
                add(Path(frame.replace('\\','/')).stem, ident, box)
    elif path.suffix.lower()=='.txt':
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.reader(f):
                if not row: continue
                if len(row)!=10: raise ValueError(f'Expected 10 MOT fields: {row}')
                if float(row[6])>0: add(row[0],row[1],row[2:6])
    else: raise ValueError('Use JSON or TXT')
    if not rows: raise ValueError('No annotations')
    return dict(sorted(rows.items()))


def audit(rows):
    counts = Counter(obj['track_id'] for objs in rows.values() for obj in objs)
    return dict(annotated_frames=len(rows),first_source_frame=min(rows),last_source_frame=max(rows),
                tracks=len(counts),boxes=sum(counts.values()),
                max_xy=[max(o['xyxy'][i] for v in rows.values() for o in v) for i in (2,3)],
                category='vehicle (no per-object class label)')


def compare(json_rows, txt_rows):
    def keys(rows): return Counter((f,*o['xyxy']) for f,objs in rows.items() for o in objs)
    a,b=keys(json_rows),keys(txt_rows)
    return dict(json_only_boxes=sum((a-b).values()),txt_only_boxes=sum((b-a).values()),common_boxes=sum((a&b).values()))


def scaled_objects(objects, width, height, source_size=None):
    sw,sh=source_size or (width,height)
    if min(sw,sh,width,height)<=0 or abs((width/height)/(sw/sh)-1)>.01:
        raise ValueError('Video and annotation size/aspect ratio mismatch')
    result=[]
    for obj in objects:
        x1,y1,x2,y2=obj['xyxy']
        if x2>sw or y2>sh: raise ValueError(f'Box outside source dimensions: {obj}; check --source-size')
        result.append(dict(track_id=obj['track_id'],xyxy=[x1*width/sw,y1*height/sh,x2*width/sw,y2*height/sh]))
    return result


def preview(video, rows, first_source_frame, output, source_size=None):
    import cv2
    import numpy as np
    cap=cv2.VideoCapture(str(video)); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    target=[min(rows), sorted(rows)[len(rows)//2],max(rows)]
    images=[]
    try:
        for f in target:
            index=f-first_source_frame
            if index<0: raise ValueError('Selected source frame precedes video start')
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,img=cap.read()
            if not ok: raise ValueError(f'Cannot read video index {index} for source frame {f}')
            h,w=img.shape[:2]
            for obj in scaled_objects(rows[f],w,h,source_size):
                x1,y1,x2,y2=map(round,obj['xyxy'])
                cv2.rectangle(img,(x1,y1),(x2,y2),(0,220,0),2)
                cv2.putText(img,str(obj['track_id']),(x1,max(y1-3,12)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,220,0),1)
            cv2.putText(img,f'video index={index}, source frame={f}',(12,h-15),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
            images.append(img)
        sheet=np.vstack(images)
        ok,buf=cv2.imencode('.jpg',sheet)
        if not ok: raise RuntimeError('Preview encoding failed')
        (output/'alignment_preview.jpg').write_bytes(buf.tobytes())
        print('Preview:',output/'alignment_preview.jpg')
    finally: cap.release()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt',type=Path,required=True);p.add_argument('--compare-txt',type=Path)
    p.add_argument('--video',type=Path);p.add_argument('--first-source-frame',type=int)
    p.add_argument('--source-size',nargs=2,type=int,metavar=('W','H'))
    p.add_argument('--output',type=Path,default=Path('reports/aicc_prepare'))
    args=p.parse_args();rows=load_annotations(args.gt)
    args.output.mkdir(parents=True,exist_ok=True)
    summary=audit(rows)
    if args.compare_txt: summary['comparison']=compare(rows,load_annotations(args.compare_txt))
    (args.output/'annotation_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    if args.video:
        if args.first_source_frame is None: p.error('Specify --first-source-frame, then inspect preview')
        preview(args.video,rows,args.first_source_frame,args.output,args.source_size)

if __name__=='__main__':main()
