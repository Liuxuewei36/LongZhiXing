import unittest,json,tempfile
from pathlib import Path
import cv2,numpy as np
from core.scene_moi import SceneLibrary,transform,choose_route,choose_corridor,exit_event,count_tracks,resample


def route(points,movement='straight',mid=1):
    return dict(moi_id=mid,movement=movement,path=resample(points,24))

def samples(points,first=0):
    return np.array([[i+first,x-.015,y-.02,x+.015,y,.9,2,x,y] for i,(x,y) in enumerate(points)],float)

class TestStage9(unittest.TestCase):
    def test_identity_transform(self):
        p=np.array([[.1,.2],[.8,.7]]);np.testing.assert_allclose(transform(p,np.eye(3)),p)
    def test_directed_route(self):
        p=resample([[.2,.2],[.2,.4],[.2,.6]],96);r=route([[.2,.2],[.2,.4],[.2,.6]])
        self.assertEqual(choose_route(p,[r])[0]['moi_id'],1)
        self.assertIsNone(choose_route(p[::-1],[r])[0])
    def test_ambiguous_moi(self):
        p=resample([[.2,.2],[.2,.6]],96)
        self.assertEqual(choose_route(p,[route(p,'left',1),route(p,'right',2)])[1],'ambiguous_moi')
    def test_corridor_parallel(self):
        p=resample([[.25,.1],[.25,.8]],96);r=route([[.2,.2],[.2,.7]])
        self.assertEqual(choose_corridor(p,[r])[0]['moi_id'],1)
        self.assertIsNone(choose_corridor(p[::-1],[r])[0])
    def test_observed_roi_exit(self):
        r=np.float32([[.1,.1],[.9,.1],[.9,.7],[.1,.7]])
        s=samples([[.4,y] for y in np.linspace(.2,.85,20)])
        hit,why=exit_event(s,r,10,30);self.assertIsNone(why);self.assertEqual(hit[2],'observed_roi_exit')
    def test_central_track_loss(self):
        r=np.float32([[0,0],[1,0],[1,1],[0,1]])
        s=samples([[.4,y] for y in np.linspace(.2,.55,20)])
        self.assertEqual(exit_event(s,r,10,50),(None,'lost_or_not_completed'))
    def test_inferred_edge_exit_censored(self):
        r=np.float32([[0,0],[1,0],[1,1],[0,1]])
        s=samples([[.4,y] for y in np.linspace(.2,.99,20)])
        self.assertEqual(exit_event(s,r,10,20)[1],'right_censored')
        self.assertEqual(exit_event(s,r,10,30)[0][2],'inferred_image_edge_exit')
    def test_unknown_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rng=np.random.default_rng(42);im=rng.integers(0,255,(450,800,3),dtype=np.uint8);cv2.imwrite(str(root/'ref.jpg'),im)
            (root/'s.json').write_text(json.dumps({'scenes':{'1':{'reference':'ref.jpg','screenshot_size':[800,450]}}}))
            lib=SceneLibrary(root/'s.json',root)
            self.assertEqual(lib.recognize([im,im])['camera'],1)
            self.assertEqual(lib.recognize([np.zeros_like(im)]*2)['status'],'unknown')
            self.assertEqual(lib.recognize([im])['status'],'unknown')
    def test_count_one_and_other_excluded(self):
        roi=np.float32([[.1,.1],[.9,.1],[.9,.7],[.1,.7]])
        s=samples([[.4,y] for y in np.linspace(.15,.85,25)])
        data=dict(metadata=dict(original_size=[1000,1000],fps=10,processed_frames=35),sample_fields=['frame_index','x1','y1','x2','y2','confidence','coco_class_id','anchor_x','anchor_y'],tracks=[{'track_id':1,'samples':s.tolist()}])
        p=np.array([[.4,.25],[.4,.65]])/np.sqrt(2)
        _,events,report=count_tracks(data,roi,[route(p)])
        self.assertEqual(len(events),1);self.assertEqual(report['counts']['straight']['Car'],1)
        _,events,report=count_tracks(data,roi,[route(p,'other')]);self.assertEqual(len(events),0);self.assertEqual(report['status']['other_movement'],1)
    def test_scene_config_coverage(self):
        lib=json.loads((Path(__file__).resolve().parents[1]/'configs/aic21_scene_library.json').read_text())['scenes']
        self.assertEqual(len(lib),20);self.assertEqual(sum(len(s['routes']) for s in lib.values()),104)
        self.assertEqual(sum(r['movement']=='other' for s in lib.values() for r in s['routes']),6)

if __name__=='__main__':unittest.main()
