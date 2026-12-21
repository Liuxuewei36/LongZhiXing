import unittest
from pathlib import Path
import cv2
import numpy as np
from core.scene_moi import resample
from core.online_scene_moi import OnlineSceneCounter
from core.verified_moi import load_topology

W=H=1000
ROI=np.float32([[.17,.17],[.83,.17],[.83,.83],[.17,.83]])
ARMS={
    'N':np.float32([[.35,0],[.65,0],[.65,.24],[.35,.24]]),
    'S':np.float32([[.35,.76],[.65,.76],[.65,1],[.35,1]]),
    'W':np.float32([[0,.35],[.24,.35],[.24,.65],[0,.65]]),
    'E':np.float32([[.76,.35],[1,.35],[1,.65],[.76,.65]])}
LOOKUP={('S','W'):(1,'left'),('S','N'):(2,'straight'),('S','E'):(3,'right'),('N','E'):(4,'left'),('N','S'):(5,'straight'),('N','W'):(6,'right')}
TOPO=dict(arms=ARMS,lookup=LOOKUP)
# Deliberately make the straight arrow too short, sharing the turning route prefix.
ROUTES=[dict(moi_id=i,movement=m,points_query=[[.50,.82],[.50,.53]],path=resample(np.array([[.50,.82],[.50,.53]])/np.sqrt(2),24)) for i,m in LOOKUP.values()]

def counter(roi=ROI,grace=10,topo=TOPO):return OnlineSceneCounter(roi,ROUTES,W,H,10,'verified',grace,topology=topo)

def row(x,y,tid=1,cls=2):return [max(0,(x-.014)*W),max(0,(y-.026)*H),min(W,(x+.014)*W),min(H,y*H),tid,.9,cls,0]

def feed(c,points,tid=1,cls=2):
    for x,y in points:c.update([row(x,y,tid,cls)],(H,W,3))

def poly(*points,n=48):return resample(np.array(points,dtype=float),n)

def lost(c,n):
    for _ in range(n):c.update([],(H,W,3))

class VerifiedTests(unittest.TestCase):
    def test_left_after_common_straight_prefix(self):
        c=counter();feed(c,poly((.5,.91),(.5,.51),(.39,.45),(.07,.45)))
        self.assertEqual(c.counts['left']['Car'],1);self.assertEqual(c.counts['straight']['Car'],0)
        self.assertEqual(c.events[0]['moi_id'],1)
    def test_right_after_common_prefix(self):
        c=counter();feed(c,poly((.5,.91),(.5,.51),(.61,.45),(.94,.45)))
        self.assertEqual(c.counts['right']['Car'],1);self.assertEqual(c.counts['straight']['Car'],0)
    def test_straight(self):
        c=counter();feed(c,poly((.5,.91),(.5,.06)));self.assertEqual(c.counts['straight']['Car'],1)
    def test_opposite_direction_left(self):
        c=counter();feed(c,poly((.5,.08),(.5,.44),(.63,.5),(.94,.5)));self.assertEqual(c.counts['left']['Car'],1)
    def test_stationary_near_boundary_jitter(self):
        c=counter();feed(c,[(.5,.18+.003*np.sin(i/2)) for i in range(100)]);lost(c,10)
        self.assertEqual(len(c.events),0);self.assertEqual(c.results[1]['status'],'stationary_or_jitter')
    def test_stationary_center_lost(self):
        c=counter();feed(c,[(.5,.5)]*50);lost(c,10);self.assertEqual(len(c.events),0)
        self.assertEqual(c.results[1]['status'],'stationary_or_jitter')
    def test_wait_then_go(self):
        c=counter();feed(c,[(.5,.80)]*50);self.assertEqual(len(c.events),0)
        feed(c,poly((.5,.80),(.5,.5),(.35,.45),(.06,.45)));self.assertEqual(c.counts['left']['Car'],1)
    def test_false_exit_then_resume(self):
        # Near ROI boundary, short box motion triggers rejected exit. Same ID comes back.
        c=counter();feed(c,[(.5,.845)]*20);feed(c,[(.5,.865)]*6);self.assertEqual(len(c.events),0)
        self.assertIn(1,c.pending);feed(c,poly((.5,.845),(.5,.5),(.35,.45),(.06,.45)));self.assertEqual(c.counts['left']['Car'],1)
    def test_association_jump(self):
        c=counter();feed(c,[(.5,.80)]*20+[(.12,.45)]*10);lost(c,10);self.assertEqual(len(c.events),0)
        self.assertEqual(c.results[1]['status'],'association_jump')
    def test_lost_at_edge_after_stopping(self):
        roi=np.float32([[0,0],[1,0],[1,1],[0,1]])
        c=counter(roi);feed(c,poly((.5,.90),(.5,.015)));feed(c,[(.5,.015)]*20);lost(c,10)
        self.assertEqual(len(c.events),0);self.assertEqual(c.results[1]['status'],'stationary_at_exit')
    def test_credible_edge_exit_waits(self):
        c=counter(np.float32([[0,0],[1,0],[1,1],[0,1]]));feed(c,poly((.5,.90),(.5,.008)))
        lost(c,9);self.assertEqual(len(c.events),0);lost(c,1);self.assertEqual(len(c.events),1)
    def test_uturn_not_counted(self):
        c=counter();feed(c,poly((.5,.91),(.5,.52),(.55,.52),(.55,.94)));lost(c,10);self.assertEqual(len(c.events),0)
    def test_duplicate_id(self):
        c=counter();feed(c,poly((.5,.91),(.5,.06)));feed(c,poly((.5,.91),(.5,.06)));self.assertEqual(len(c.events),1)
    def test_eof_never_forces_edge_exit(self):
        c=counter(np.float32([[0,0],[1,0],[1,1],[0,1]]));feed(c,poly((.5,.90),(.5,.01)));c.finish();self.assertEqual(len(c.events),0)
    def test_unknown_arm_does_not_fall_back_to_straight(self):
        c=counter();feed(c,poly((.50,.60),(.50,.28),(.50,.04)));lost(c,10);self.assertEqual(len(c.events),0)
    def test_overlay(self):
        c=counter();feed(c,poly((.5,.91),(.5,.06)));im=c.annotate(np.zeros((H,W,3),np.uint8));self.assertEqual(im.shape,(H,W,3));self.assertGreater(im.sum(),0)
    def test_topology_config_consistency(self):
        # Match the official cam_6 IDs as stated in the dataset movement descriptions.
        routes=[dict(moi_id=i,movement=('right','straight','left')[(i-1)%3]) for i in range(1,13)]
        p=Path(__file__).resolve().parents[1]/'configs/aic21_verified_topology.json'
        t=load_topology(p,dict(camera=6,homography=np.eye(3).tolist()),routes)
        self.assertEqual(len(t['lookup']),12);self.assertEqual(t['lookup'][('SE','SW')],(9,'left'))
        self.assertIsNone(load_topology(p,dict(camera=999,homography=np.eye(3).tolist()),routes))
if __name__=='__main__':unittest.main()
