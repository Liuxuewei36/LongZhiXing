"""Replay cached Stage 1 tracks. Known camera and identity alignment; no GT."""
import argparse,csv,gzip,json,zipfile
from pathlib import Path
import numpy as np
from core.scene_moi import SceneLibrary
from core.verified_moi import load_topology
from core.online_scene_moi import OnlineSceneCounter
ROOT=Path(__file__).resolve().parent

def replay(data,seconds):
    m=data['metadata']; w,h=m['original_size'];fps=float(m['fps']);cam=int(m['camera'])
    n=min(int(m['processed_frames']),round(seconds*fps)) if seconds else int(m['processed_frames'])
    lib=SceneLibrary.__new__(SceneLibrary);lib.scenes=json.loads((ROOT/'configs/aic21_scene_library.json').read_text(encoding='utf-8'))['scenes']
    r=dict(status='recognized',camera=cam,homography=np.eye(3).tolist())
    roi,routes=lib.calibrated(r,w/h);top=load_topology(ROOT/'configs/aic21_verified_topology.json',r,routes)
    frames=[[] for _ in range(n)]
    for t in data['tracks']:
        for s in t['samples']:
            f=int(s[0])
            if 0<=f<n:frames[f].append([s[1]*w,s[2]*h,s[3]*w,s[4]*h,t['track_id'],s[5],s[6],0])
    c=OnlineSceneCounter(roi,routes,w,h,fps,'zone_transition',max(31,int(fps)+1),topology=top)
    for frame in frames:c.update(frame,(h,w,3))
    c.finish()
    return dict(video=m['video'],split=m['split'],camera=cam,fps=fps,zones=len(top['arms']),target_mois=len(top['lookup']),**c.diagnostics()),c

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=ROOT/'data/aic21_processed/stage1');p.add_argument('--videos',nargs='+',default=['cam_5','cam_15','cam_20']);p.add_argument('--seconds',type=float,default=60);p.add_argument('--output',type=Path,default=ROOT/'reports/aic21_stage10_5_replay');a=p.parse_args()
    if a.seconds<0:p.error('seconds must be nonnegative')
    a.output.mkdir(parents=True,exist_ok=True);rows=[];reports=[];archive=zipfile.ZipFile(a.input) if a.input.suffix=='.zip' else None
    try:
        for name in a.videos:
            name=Path(name).stem
            if archive:
                matches=[x for x in archive.namelist() if x.endswith('/trajectories/'+name+'.json.gz')]
                if len(matches)!=1:raise ValueError(f'No unique archive track file for {name}')
                data=json.loads(gzip.decompress(archive.read(matches[0])))
            else:
                with gzip.open(a.input/'trajectories'/f'{name}.json.gz','rt',encoding='utf-8') as f:data=json.load(f)
            rep,c=replay(data,a.seconds);reports.append(rep)
            row=dict(video=name,split=rep['split'],frames=rep['frames'],zones=rep['zones'],target_mois=rep['target_mois'],left=sum(rep['counts']['left'].values()),straight=sum(rep['counts']['straight'].values()),right=sum(rep['counts']['right'].values()),total=rep['total'],zone_events=sum(rep['zone_transition_counts'].values()),roi_fallback=rep['roi_exit_or_edge_total'])
            rows.append(row);folder=a.output/name;folder.mkdir(exist_ok=True)
            (folder/'metrics.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False),encoding='utf-8')
            if c.events:
                fields=sorted({k for x in c.events for k in x})
                with (folder/'events.csv').open('w',encoding='utf-8-sig',newline='') as f:
                    wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(c.events)
            print(row,flush=True);del data,c
    finally:
        if archive:archive.close()
    (a.output/'metrics.json').write_text(json.dumps({'scope':'Cached Stage 1 predictions; known camera ID and identity alignment; different event definition from official ROI exits; no independent GT','videos':reports},indent=2,ensure_ascii=False),encoding='utf-8')
    with (a.output/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
