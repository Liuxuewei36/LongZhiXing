"""Supplemental opposite-carriageway transitions, no official MOI relabeling."""
import json,unittest
from pathlib import Path
import numpy as np
from core.scene_moi import SceneLibrary
from core.verified_moi import load_topology
from core.online_scene_moi import OnlineSceneCounter
ROOT=Path(__file__).resolve().parents[1]
LIB=SceneLibrary.__new__(SceneLibrary);LIB.scenes=json.loads((ROOT/'configs/aic21_scene_library.json').read_text(encoding='utf-8'))['scenes']

def counter(cam=10):
    r=dict(status='recognized',camera=cam,homography=np.eye(3).tolist());roi,routes=LIB.calibrated(r,1920/1080);top=load_topology(ROOT/'configs/aic21_verified_topology.json',r,routes)
    return OnlineSceneCounter(roi,routes,1920,1080,10,'zone_transition',31,top)

def feed(c,points,tid=1):
    for x,y in points:
        c.update([[(x-.015)*1920,(y-.045)*1080,(x+.015)*1920,y*1080,tid,.95,2,0]],(1080,1920,3))

def path():return np.linspace([.96,.46],[.69,.16],50)

class AuxiliaryTests(unittest.TestCase):
    def test_forward_counts_early_and_only_once(self):
        c=counter();feed(c,path());self.assertEqual(len(c.events),1)
        e=c.events[0];self.assertEqual((e['movement'],e['event_scope'],e['moi_id']),('straight','auxiliary',1001));self.assertLess(e['event_frame'],49)
        feed(c,np.repeat([[.69,.16]],40,axis=0));c.finish();self.assertEqual(len(c.events),1)
        d=c.diagnostics();self.assertEqual(d['official_moi_total'],0);self.assertEqual(d['moi_counts'],{});self.assertEqual(d['auxiliary_total'],1);self.assertEqual(d['counts']['straight']['Car'],1)
    def test_reverse_rejected(self):
        c=counter();feed(c,path()[::-1]);c.finish();self.assertFalse(c.events)
    def test_stationary_rejected(self):
        c=counter();feed(c,np.repeat([[.94,.44]],100,axis=0));c.finish();self.assertFalse(c.events)
    def test_near_only_rejected(self):
        c=counter();feed(c,np.linspace([.96,.46],[.92,.42],20));c.finish();self.assertFalse(c.events)
    def test_wait_then_move(self):
        c=counter();feed(c,np.repeat([[.96,.46]],50,axis=0));self.assertFalse(c.events);feed(c,path());c.finish();self.assertEqual(len(c.events),1)
    def test_official_pair_unmodified(self):
        c=counter();self.assertEqual(c.topology['lookup'],{('IN','R'):(1,'right'),('IN','S'):(2,'straight'),('IN','L'):(3,'left')})
        feed(c,np.linspace([.40,.35],[.28,.90],60));c.finish();self.assertEqual(len(c.events),1);self.assertEqual(c.events[0]['moi_id'],2);self.assertEqual(c.events[0]['event_scope'],'official_moi')
        self.assertEqual(c.diagnostics()['auxiliary_total'],0)
    def test_other_camera_unchanged(self):self.assertIsNone(counter(6).aux_engine)
    def test_no_exit_inference_aux(self):
        c=counter();feed(c,np.linspace([.96,.46],[.89,.39],12));
        for _ in range(40):c.update([], (1080,1920,3))
        c.finish();self.assertFalse(c.events)

if __name__=='__main__':unittest.main()
