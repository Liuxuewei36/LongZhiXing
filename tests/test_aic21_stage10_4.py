"""Zone transition regression tests, synthetic tracks; no detector/GPU."""
import unittest
import numpy as np
from core.online_scene_moi import OnlineSceneCounter
from core.zone_transition import ZoneTransition
from test_aic21_stage10_verified import W,H,TOPO,ROUTES,feed,lost,poly
from test_aic21_stage10_2 import P
from core.verified_moi import load_topology
from core.scene_moi import resample
import json
from pathlib import Path

# ROI covers the entire image: every test below confirms no outer exit is needed.
ROI=np.float32([[0,0],[1,0],[1,1],[0,1]])
TOP={**TOPO,'zone_transition_enabled':True}
def counter(topo=TOP):return OnlineSceneCounter(ROI,ROUTES,W,H,10,'zone_transition',31,topology=topo)

class ZoneTests(unittest.TestCase):
    def test_turn_inside_roi_immediate(self):
        c=counter();feed(c,poly((.5,.91),(.5,.51),(.39,.45),(.12,.45)))
        self.assertEqual(c.counts['left']['Car'],1)
        self.assertEqual(c.events[0]['completion'],'observed_zone_transition')
        self.assertEqual(c.events[0]['zone_sequence'],'S>W')
        self.assertLess(c.events[0]['event_frame'],c.frames-1)
    def test_right_inside_roi(self):
        c=counter();feed(c,poly((.5,.91),(.5,.51),(.61,.45),(.89,.45)))
        self.assertEqual(c.counts['right']['Car'],1);self.assertEqual(c.counts['straight']['Car'],0)
    def test_straight_requires_destination(self):
        c=counter();feed(c,poly((.5,.91),(.5,.52)));self.assertEqual(len(c.events),0)
        feed(c,poly((.5,.52),(.5,.10)));self.assertEqual(c.counts['straight']['Car'],1)
    def test_same_turn_reverse_direction(self):
        c=counter();feed(c,poly((.5,.08),(.5,.44),(.63,.5),(.90,.5)))
        self.assertEqual(c.events[0]['moi_id'],4)
    def test_stopped_or_waiting(self):
        c=counter();feed(c,[(.5,.85+.001*np.sin(i)) for i in range(80)]);self.assertEqual(len(c.events),0)
        feed(c,poly((.5,.85),(.5,.5),(.35,.45),(.10,.45)));self.assertEqual(len(c.events),1)
    def test_overlap_never_assigns_two_zones(self):
        arm=np.float32([[.1,.1],[.5,.1],[.5,.5],[.1,.5]])
        top={**TOP,'arms':{'A':arm,'B':arm.copy()},'lookup':{('A','B'):(1,'straight')}}
        c=counter(top);feed(c,poly((.2,.2),(.4,.4)));c.finish();self.assertEqual(len(c.events),0)
    def test_one_frame_touch(self):
        c=counter();feed(c,poly((.5,.9),(.5,.52)));feed(c,[(.12,.45),(.5,.51),(.5,.50)]);c.finish();self.assertEqual(len(c.events),0)
    def test_gap_no_invented_transition(self):
        c=counter();feed(c,poly((.5,.91),(.5,.5)));lost(c,10);feed(c,poly((.20,.45),(.08,.45)));c.finish();self.assertEqual(len(c.events),0)
    def test_jump_no_transition(self):
        c=counter();feed(c,[(.5,.9)]*12);feed(c,poly((.12,.45),(.02,.45)));c.finish();self.assertEqual(len(c.events),0)
    def test_unknown_origin(self):
        c=counter();feed(c,poly((.5,.5),(.5,.10)));c.finish();self.assertEqual(len(c.events),0)
    def test_uturn_stays_uncounted(self):
        c=counter();feed(c,poly((.5,.91),(.5,.50),(.55,.52),(.55,.92)));c.finish();self.assertEqual(len(c.events),0)
    def test_same_id_count_once_and_not_reopened(self):
        c=counter();p=poly((.5,.91),(.5,.51),(.39,.45),(.12,.45));feed(c,p);feed(c,p);c.finish();self.assertEqual(len(c.events),1);self.assertEqual(len(c.reopened),0)
    def test_other_scene_requires_explicit_calibration(self):
        with self.assertRaises(ValueError):counter(TOPO)
    def test_short_cam6_corner_without_central_gap(self):
        root=Path(__file__).resolve().parents[1]
        raw=json.loads((root/'configs/aic21_scene_library.json').read_text())['scenes']['6']
        routes=[dict(moi_id=r['moi_id'],movement=r['movement'],path=resample(np.array(r['points'])*[.8,.6],24)) for r in raw['routes']]
        t=load_topology(root/'configs/aic21_verified_topology.json',dict(camera=6,homography=np.eye(3).tolist()),routes)
        c=OnlineSceneCounter(ROI,routes,1280,960,10,'zone_transition',31,t)
        # Same corner used by Stage 10.2 regression: only one inter-arm sample.
        for x,y in P:
            c.update([[max(0,(x-.014)*1280),max(0,(y-.026)*960),min(1280,(x+.014)*1280),y*960,1,.9,2,0]],(960,1280,3))
        self.assertEqual(len(c.events),1);self.assertEqual(c.events[0]['moi_id'],1)
    def test_early_event_separate_diagnostics(self):
        c=counter();feed(c,poly((.5,.91),(.5,.06)));d=c.diagnostics();self.assertEqual(d['zone_transition_counts']['straight'],1);self.assertEqual(d['roi_exit_or_edge_total'],0)
    def test_post_count_track_diagnostic(self):
        c=counter();feed(c,poly((.5,.91),(.5,.06)));feed(c,[(.5,.06)]*20);c.finish()
        r=c.review_data()['tracks'][0];self.assertTrue(r['post_count_samples'])
        self.assertGreater(r['post_count_samples'][0][0],r['last_frame']);self.assertEqual(len(c.events),1)
    def test_destination_stopped_before_progress(self):
        c=counter();feed(c,poly((.5,.91),(.5,.5),(.25,.45)));feed(c,[(.23,.45)]*30);c.finish();self.assertEqual(len(c.events),0)
    def test_other_movement_route_does_not_keyerror_or_accumulate(self):
        other_top={**TOP,'lookup':{**TOP['lookup'],('S','W'):(99,'other')}}
        c=counter(other_top)
        feed(c,poly((.5,.91),(.5,.51),(.39,.45),(.12,.45)))
        self.assertEqual(len(c.events),0)
        self.assertEqual(sum(sum(v.values()) for v in c.counts.values()),0)
        self.assertEqual(c.results[1]['status'],'other_movement')
    def test_load_topology_accepts_utf8_bom(self):
        import tempfile
        root=Path(__file__).resolve().parents[1]
        raw_text=(root/'configs/aic21_verified_topology.json').read_text(encoding='utf-8')
        raw_scene=json.loads((root/'configs/aic21_scene_library.json').read_text(encoding='utf-8'))['scenes']['6']
        routes=[dict(moi_id=r['moi_id'],movement=r['movement'],path=resample(np.array(r['points'])*[.8,.6],24)) for r in raw_scene['routes']]
        with tempfile.TemporaryDirectory() as td:
            bom_cfg=Path(td)/'topo_bom.json'
            bom_cfg.write_bytes(('\ufeff'+raw_text).encode('utf-8'))
            loaded=load_topology(bom_cfg,dict(camera=6,homography=np.eye(3).tolist()),routes)
            self.assertIsNotNone(loaded)
            self.assertTrue(loaded['zone_transition_enabled'])

if __name__=='__main__':unittest.main()
