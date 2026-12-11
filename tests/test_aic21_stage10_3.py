import unittest
from unittest.mock import patch
import numpy as np
from core.turn_gate import directed_gate_passage, resolve_turn_gate
from core.scene_moi import resample
from core.online_scene_moi import OnlineSceneCounter
from test_aic21_stage10_verified import counter, feed, lost, ROI, ROUTES, TOPO, W,H

class TurnGateTests(unittest.TestCase):
    def setUp(self):
        self.ref=resample(np.array([[.10,.20],[.22,.20],[.30,.24],[.30,.40]]),24)
        self.p=resample(np.array([[.05,.20],[.22,.20],[.30,.24],[.30,.46]]),60)
        self.f=np.arange(len(self.p))
    def test_observed_ordered_passage(self):
        v=directed_gate_passage(self.p,self.f,self.ref,10)
        self.assertIsNotNone(v);self.assertTrue(np.all(np.diff(v['gate_frames'])>0))
    def test_stationary_rejected(self):
        self.assertIsNone(directed_gate_passage(np.tile(self.p[0],(60,1)),self.f,self.ref,10))
    def test_reverse_rejected(self):
        self.assertIsNone(directed_gate_passage(self.p[::-1],self.f,self.ref,10))
    def test_incomplete_prefix_rejected(self):
        self.assertIsNone(directed_gate_passage(self.p[:30],self.f[:30],self.ref,10))
    def test_long_observation_gap_rejected(self):
        self.assertIsNone(directed_gate_passage(self.p,self.f*10,self.ref,10))
    def test_parallel_off_route_rejected(self):
        self.assertIsNone(directed_gate_passage(self.p+np.array([0,.12]),self.f,self.ref,10))
    def test_straight_conflict_not_silently_counted(self):
        s=np.zeros((20,9));s[:,0]=np.arange(20);s[:,1:5]=[.2,.2,.25,.25];s[:,5]=.9;s[:,6]=2
        base={'status':'counted','movement':'straight','moi_id':2,'vehicle_class':'Car'}
        cand=[{'moi_id':2,'movement':'straight'},{'moi_id':1,'movement':'right'}]
        with patch('core.turn_gate.resolve_verified',return_value=base),patch('core.turn_gate.motion_evidence',return_value=({},None,{})),patch('core.turn_gate.gate_candidates',return_value=(cand,'N','S')):
            out=resolve_turn_gate(s,np.float32([[0,0],[1,0],[1,1],[0,1]]),[],100,100,10,'observed_roi_exit',{'turn_gate_enabled':True})
        self.assertEqual(out['status'],'turn_vs_straight_ambiguous');self.assertIsNone(out['movement'])
    def test_other_camera_keeps_base(self):
        base={'status':'lost_or_not_completed'}
        with patch('core.turn_gate.resolve_verified',return_value=base):
            self.assertEqual(resolve_turn_gate([],[],[],1,1,10,'inferred_image_edge_exit',None),base)
    def test_stationary_never_counted_online(self):
        c=OnlineSceneCounter(ROI,ROUTES,W,H,10,'turn_gate',10,topology={**TOPO,'turn_gate_enabled':True})
        feed(c,[(.50,.50)]*100);lost(c,10);c.finish()
        self.assertEqual(len(c.events),0)
    def test_eof_no_inferred_completion(self):
        c=OnlineSceneCounter(ROI,ROUTES,W,H,10,'turn_gate',10,topology={**TOPO,'turn_gate_enabled':True})
        feed(c,[(.50,.50)]*30);c.finish();self.assertEqual(len(c.events),0)

if __name__=='__main__':unittest.main()
