import json,unittest
from pathlib import Path
import numpy as np
from core.verified_moi import load_topology
from core.online_scene_moi import OnlineSceneCounter
ROOT=Path(__file__).resolve().parents[1]
LIB=json.loads((ROOT/'configs/aic21_scene_library.json').read_text(encoding='utf-8'))['scenes']
CFG=ROOT/'configs/aic21_verified_topology.json'
def load(cam):
    return load_topology(CFG,dict(camera=cam,homography=np.eye(3).tolist()),LIB[str(cam)]['routes'])
class MultiSceneTests(unittest.TestCase):
    def test_all_cameras_have_target_moi_mapping(self):
        total=0
        for k,s in LIB.items():
            t=load(int(k));self.assertTrue(t['zone_transition_enabled']);self.assertGreaterEqual(len(t['arms']),2)
            self.assertEqual({(int(r['moi_id']),r['movement']) for r in s['routes'] if r['movement'] in ('left','straight','right')},set(t['lookup'].values()));total+=len(t['lookup'])
        self.assertEqual(total,98)
    def test_cam6_mapping(self):
        self.assertEqual(load(6)['lookup'][('NW','SW')],(1,'right'))
        self.assertEqual(load(6)['lookup'][('SW','NW')],(12,'left'))
    def test_cam5_four_arms(self):
        self.assertEqual(len(load(5)['lookup']),12);self.assertEqual(load(5)['lookup'][('NE','SE')],(6,'left'))
    def test_cam8_three_arms(self):
        self.assertEqual(len(load(8)['arms']),3);self.assertEqual(load(8)['lookup'][('E','W')],(4,'left'))
    def test_single_approach(self):
        for cam in range(10,14):self.assertTrue(all(a=='IN' for a,b in load(cam)['lookup']))
    def test_mainline_excludes_ramps(self):
        for cam in range(1,4):self.assertEqual({x[0] for x in load(cam)['lookup'].values()},{1,2})
    def test_urban_only_straight(self):
        for cam in range(14,21):self.assertEqual({x[1] for x in load(cam)['lookup'].values()},{'straight'})
    def test_unknown(self):self.assertIsNone(load_topology(CFG,dict(camera=999,homography=np.eye(3).tolist()),[]))
    def test_transform(self):
        t=load_topology(CFG,dict(camera=5,homography=[[1,0,.01],[0,1,.02],[0,0,1]]),LIB['5']['routes'])
        np.testing.assert_allclose(t['arms']['NW'],load(5)['arms']['NW']+[.01,.02],atol=1e-6)
    def test_stationary_all_scenes(self):
        for k,s in LIB.items():
            w,h=s['screenshot_size'];c=OnlineSceneCounter(np.float32(s['roi_normalized']),s['routes'],w,h,10,'zone_transition',31,load(int(k)))
            for f in range(50):c.update([[w*.48,h*.48,w*.52,h*.52,1,.9,2,0]],(h,w,3))
            c.finish();self.assertEqual(len(c.events),0)
    def test_ui_only_zone_policy(self):
        s=(ROOT/'pages/01_AIC21_Auto_Movement.py').read_text(encoding='utf-8');self.assertIn("policy='zone_transition'",s);self.assertNotIn("st.radio('MOI 匹配策略'",s)
if __name__=='__main__':unittest.main()
