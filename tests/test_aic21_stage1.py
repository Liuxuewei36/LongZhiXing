"""Stage-1 tests: no actual detector inference or GPU required."""
import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

spec=importlib.util.spec_from_file_location('stage1',Path(__file__).resolve().parents[1]/'utils'/'prepare_aic21_dataset.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class TestStage1(unittest.TestCase):
    def test_camera_id(self):
        self.assertEqual(m.camera_id('cam_7_dawn.mp4'),7)
        self.assertEqual(m.camera_id('cam_10.mp4'),10)
        with self.assertRaises(ValueError): m.camera_id('demo.mp4')

    def test_inventory_split_and_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);vd=root/'Dataset_A';vd.mkdir()
            (vd/'list_video_id.txt').write_text('1 cam_1.mp4\n2 cam_1_rain.mp4\n3 cam_5.mp4\n4 cam_10.mp4\n')
            (vd/'datasetA_vid_stats.txt').write_text('vid_name\tfps\tframe_num\ncam_1.mp4\t10/1\t100\ncam_1_rain.mp4\t8/1\t80\ncam_5.mp4\t10/1\t100\ncam_10.mp4\t10/1\t100\n')
            (vd/'list_class_id.txt').write_text('1 Car\n2 Truck')
            for v in ('cam_1','cam_1_rain','cam_5','cam_10'): (vd/(v+'.mp4')).touch()
            (root/'ROIs').mkdir();(root/'ROIs'/'cam_10.txt').write_text('2,228\n1916,300\n1916,1076\n2,1074\n')
            data=m.inventory(root,[10],[5]);self.assertEqual(data['total_frames'],380)
            self.assertEqual(data['split_cameras'],{'train':[1],'val':[10],'test':[5]})
            self.assertEqual([x['split'] for x in data['videos'][:2]],['train','train'])
            self.assertEqual(data['cameras'][-1]['roi_pixels'][0],[2,228])
            (vd/'cam_5.mp4').unlink()
            with self.assertRaises(FileNotFoundError): m.inventory(root,[10],[5])

    def test_track_features(self):
        rows=[(i,.1+i*.015,.2,.2+i*.015,.3,.9,2) for i in range(20)]
        r=m.track_features(3,rows,10,1920,1080,12,.035,1)
        self.assertTrue(r['candidate_for_clustering']);self.assertEqual(r['observations'],20)
        self.assertEqual(r['samples'][0][7:9],[.15,.3]);self.assertIsNone(r['samples'][0][9])
        self.assertAlmostEqual(r['samples'][1][10],0)
        self.assertGreater(r['samples'][1][9],0)
        self.assertEqual(r['vehicle_class_prediction'],'Car')

    def test_stationary_rejected_but_retained(self):
        r=m.track_features(3,[(i,.1,.2,.2,.3,.9,7) for i in range(20)],10,1920,1080,12,.035,1)
        self.assertFalse(r['candidate_for_clustering']);self.assertEqual(len(r['samples']),20)
        self.assertIn('small_net_displacement',r['quality_flags'])

    def test_gap_flag(self):
        r=m.track_features(3,[(0,.1,.2,.2,.3,.9,2),(20,.3,.2,.4,.3,.9,2)],10,1920,1080,2,.035,1)
        self.assertIn('large_temporal_gap',r['quality_flags'])

    def test_video_smoke_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'Dataset_A').mkdir();out=root/'output';out.mkdir()
            video_path=root/'Dataset_A'/'cam_10.mp4'
            writer=cv2.VideoWriter(str(video_path),cv2.VideoWriter_fourcc(*'mp4v'),10,(160,90))
            if not writer.isOpened(): self.skipTest('mp4v unavailable')
            for i in range(20): writer.write(np.full((90,160,3),i*2,dtype=np.uint8))
            writer.release()
            v=dict(video_id=21,video='cam_10.mp4',camera=10,split='val',fps=10.,expected_frames=20,size_bytes=video_path.stat().st_size,path='Dataset_A/cam_10.mp4')
            scene=dict(roi_pixels=[[0,0],[159,0],[159,89],[0,89]])
            args=SimpleNamespace(max_frames=0,max_width=1920,overwrite=False,warmup=2,track_high=.25,track_low=.1,progress_every=500,min_points=12,min_travel=.035,max_gap_seconds=1)
            class Det:
                name='fake-test-only';calls=0
                def detect(self,frame,conf): self.calls+=1;return np.empty((0,6))
            class Acc:
                def synchronize(self): pass
                def info(self): return {'device':'test-only'}
            def factory(*a): return {'i':0}
            def update(t,d,f):
                i=t['i'];t['i']+=1
                return np.array([[10+i*2,20,30+i*2,40,1,.9,2,0]],float)
            det=Det();kwargs=dict(tracker_factory=factory,track_update=update,resize=lambda f,max_width:f)
            result=m.extract_video(root,v,scene,out,args,det,Acc(),'test-signature',**kwargs)
            self.assertEqual(result['processed_frames'],20);self.assertEqual(result['track_ids'],1);self.assertEqual(det.calls,22)
            self.assertTrue(result['full_video']);self.assertEqual(result['candidate_tracks'],1)
            with gzip.open(out/'trajectories/cam_10.json.gz','rt',encoding='utf-8') as f: data=json.load(f)
            self.assertEqual(len(data['tracks'][0]['samples']),20)
            self.assertEqual(data['tracks'][0]['samples'][-1][0],19)
            self.assertTrue((out/'previews/cam_10.jpg').is_file())
            m.extract_video(root,v,scene,out,args,det,Acc(),'test-signature',**kwargs)
            self.assertEqual(det.calls,22)
            with self.assertRaises(RuntimeError):m.extract_video(root,v,scene,out,args,det,Acc(),'another-signature',**kwargs)

if __name__=='__main__': unittest.main()
