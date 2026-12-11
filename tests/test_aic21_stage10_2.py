"""Regression of short corner turns; no video, no GT or GPU needed."""
import json
from pathlib import Path
import unittest
import numpy as np
from core.verified_moi import load_topology, choose_topology
from utils.match_aic21_moi import resample
from test_aic21_stage10_verified import counter, feed, lost

ROOT=Path(__file__).resolve().parents[1]
SCALE=np.array([.8,.6])
# A synthetic directed corner path with only one observation outside both arms.
P=np.array([[.162,.203],[.163,.204],[.165,.208],[.169,.212],[.175,.222],[.179,.233],[.177,.245],[.169,.256],[.158,.271],[.145,.283],[.127,.294],[.11,.31],[.095,.325],[.077,.341],[.061,.355],[.047,.369],[.032,.376]])

class CornerTests(unittest.TestCase):
    def setUp(self):
        c=json.loads((ROOT/'configs/aic21_scene_library.json').read_text(encoding='utf-8'))['scenes']['6']
        self.routes=[dict(moi_id=r['moi_id'],movement=r['movement'],path=resample(np.array(r['points'])*SCALE,24)) for r in c['routes']]
        self.top=load_topology(ROOT/'configs/aic21_verified_topology.json',dict(camera=6,homography=np.eye(3).tolist()),self.routes)
    def classify(self,p=P,top=None,routes=None):
        return choose_topology(None,dict(anchor=p*SCALE,scale=SCALE),self.top if top is None else top,self.routes if routes is None else routes,10)
    def test_short_corner_with_unique_route(self):
        r,method,extra=self.classify()
        self.assertEqual(r['moi_id'],1);self.assertEqual(method,'matched_short_corner');self.assertEqual(extra['inter_arm_observations'],1)
    def test_unconfigured_scene_retains_central_rule(self):
        r,reason,_=self.classify(top={**self.top,'corner_moi_ids':set()})
        self.assertIsNone(r);self.assertEqual(reason,'missing_intersection_traversal')
    def test_reverse_or_same_arm_not_recovered(self):
        r,_,_=self.classify(P[::-1]);self.assertIsNone(r)
        r,_,_=self.classify(np.tile(P[0],(17,1)));self.assertIsNone(r)
    def test_competing_route_rejected(self):
        alt=[dict(r) for r in self.routes]
        alt[1]['path']=alt[0]['path'].copy()
        r,reason,_=self.classify(routes=alt)
        self.assertIsNone(r);self.assertEqual(reason,'corner_route_unconfirmed')
    def test_unmatched_arrow_rejected(self):
        alt=[dict(r) for r in self.routes];alt[0]['path']=alt[0]['path'][::-1].copy()
        r,reason,_=self.classify(routes=alt)
        self.assertIsNone(r);self.assertEqual(reason,'corner_route_unconfirmed')
    def test_review_trace_does_not_count_stopped_car(self):
        c=counter();feed(c,[(.5,.5)]*200);lost(c,10);c.finish()
        self.assertEqual(len(c.events),0)
        x=c.review_data()['tracks'][0]
        self.assertEqual(x['status'],'stationary_or_jitter');self.assertEqual(x['observations'],200)
        self.assertLessEqual(len(x['samples']),120);self.assertEqual(x['samples'][0][0],0);self.assertEqual(x['samples'][-1][0],199)
    def test_eof_trace_does_not_count(self):
        c=counter();feed(c,[(.5,.5)]*20);c.finish()
        self.assertEqual(len(c.events),0);self.assertEqual(c.review_data()['tracks'][0]['status'],'right_censored_at_end')
if __name__=='__main__':unittest.main()
