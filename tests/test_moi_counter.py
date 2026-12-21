"""Rule-level tests using synthetic tracks, NOT measured real-road results.
Run: python -m unittest discover -s tests -p test_moi_counter.py
"""
import unittest
from pathlib import Path
from core.movement_tracker import MovementCounter, load_moi_config

CFG=Path(__file__).resolve().parents[1]/'configs'/'moi_cam_10.json'
W,H=1280,720

class TestMOICounter(unittest.TestCase):
    def setUp(self):
        self.c=MovementCounter(load_moi_config(CFG),10);self.f=0
    def step(self,p=None,tid=1,cls=2):
        if p is None:rows=[]
        else:
            x,y=p
            rows=[[(x-.025)*W,(y-.07)*H,(x+.025)*W,y*H,tid,.9,cls]]
        self.c.update(rows,self.f,(H,W,3),self.f/10);self.f+=1
    def drive(self,ps,cls=2):
        for p in ps:self.step(p,cls=cls)
    def vanish(self):
        for _ in range(12):self.step()
    def test_through_full_exit(self):
        self.drive([(.38,.34),(.36,.46),(.34,.55),(.32,.62),(.31,.80),(.30,.96),(.29,1.10)])
        self.assertEqual(self.c.counts['下行直行']['Car'],1)
        self.assertEqual(self.c.events[0]['exit_kind'],'observed_roi_exit')
        self.vanish();self.assertEqual(len(self.c.events),1)
    def test_right_turn_left_border(self):
        self.drive([(.24,.35),(.15,.46),(.12,.55),(.09,.60),(.04,.65),(.015,.66)])
        self.assertEqual(len(self.c.events),0);self.vanish()
        self.assertEqual(self.c.counts['画面左转']['Car'],1)
        self.assertEqual(self.c.events[0]['exit_kind'],'inferred_border_exit')
    def test_left_turn_right_border(self):
        self.drive([(.51,.35),(.52,.46),(.53,.57),(.63,.65),(.78,.65),(.91,.64),(.985,.64)],cls=7)
        self.vanish();self.assertEqual(self.c.counts['画面右转']['Truck'],1)
    def test_through_lower_left_border(self):
        self.drive([(.29,.35),(.25,.46),(.21,.55),(.18,.66),(.12,.79),(.06,.91),(.015,.97)])
        self.vanish();self.assertEqual(self.c.counts['下行直行']['Car'],1)
    def test_cross_traffic_is_not_counted(self):
        self.drive([(.90,.65),(.60,.65),(.40,.65),(.20,.65),(.015,.65)])
        self.vanish();self.assertEqual(len(self.c.events),0)
    def test_central_loss_is_not_counted(self):
        self.drive([(.38,.34),(.36,.46),(.34,.55),(.33,.60),(.32,.63)])
        self.vanish();self.assertEqual(len(self.c.events),0)
    def test_uturn_top_exit_is_not_counted(self):
        self.drive([(.51,.35),(.52,.46),(.53,.57),(.64,.65),(.76,.57),(.81,.45),(.80,.32),(.79,.20),(.78,.16)])
        self.vanish();self.assertEqual(len(self.c.events),0)
    def test_incomplete_trajectory_not_counted(self):
        self.drive([(.38,.34),(.36,.46),(.34,.55),(.33,.60)])
        self.assertEqual(len(self.c.events),0)
        self.assertEqual(self.c.status()['pending'],1)
    def test_display_mapping_preserves_official_ids(self):
        self.assertEqual([(m.id,m.name,m.official_name,m.image_arrow) for m in self.c.lanes],[(1,'画面左转','右转',(-1,0)),(2,'下行直行','直行',(0,1)),(3,'画面右转','左转',(1,0))])
    def test_upward_two_gates_separate_counts(self):
        self.drive([(.95,.46),(.92,.41),(.90,.38),(.86,.34),(.83,.30),(.80,.27)],cls=7)
        self.assertEqual(self.c.up_counts['Truck'],1)
        self.assertEqual(len(self.c.up_events),1)
        self.assertEqual(len(self.c.events),0)
        self.assertEqual(sum(sum(x.values()) for x in self.c.counts.values()),0)
        self.assertEqual(self.c.display_counts()[self.c.up_name]['Truck'],1)
    def test_upward_reverse_wrong_direction(self):
        self.drive([(.80,.27),(.83,.30),(.86,.34),(.90,.38),(.92,.41),(.95,.46)])
        self.assertEqual(len(self.c.up_events),0)
    def test_upward_no_entry(self):
        self.drive([(.86,.35),(.83,.30),(.80,.27)])
        self.assertEqual(len(self.c.up_events),0)
    def test_upward_wrong_road(self):
        self.drive([(.50,.46),(.48,.38),(.46,.34),(.44,.30),(.42,.27)])
        self.assertEqual(len(self.c.up_events),0)
    def test_upward_loss_does_not_count(self):
        self.drive([(.95,.46),(.92,.41),(.90,.38),(.86,.34)])
        self.vanish();self.assertEqual(len(self.c.up_events),0)
    def test_upward_no_duplicate(self):
        ps=[(.95,.46),(.92,.41),(.90,.38),(.86,.34),(.83,.30),(.80,.27)]
        self.drive(ps);self.drive(list(reversed(ps)));self.drive(ps)
        self.assertEqual(len(self.c.up_events),1)
    def test_upward_interrupted_track(self):
        self.drive([(.95,.46),(.92,.41),(.90,.38)])
        for _ in range(5):self.step()
        self.drive([(.86,.34),(.83,.30),(.80,.27)])
        self.assertEqual(len(self.c.up_events),0)
    def test_two_wheel_excluded(self):
        self.drive([(.38,.34),(.36,.46),(.34,.55),(.32,.62),(.30,.96),(.29,1.10)],cls=3)
        self.assertEqual(len(self.c.events),0)
    def test_unconfirmed_observed_roi_exit_does_not_prematurely_finish_track(self):
        # Cross stop gate into prior=2, wait inside ROI near bottom edge, then
        # step just outside ROI with dy=0.011 (<=0.012) so _exit_edge(s) is None.
        self.drive([(.38,.34),(.36,.46),(.34,.55),(.32,.62),(.31,.85)])
        for _ in range(7):
            self.step((.30,1.057))
        self.step((.30,1.068))
        self.assertEqual(len(self.c.events),0)
        self.assertFalse(self.c.states[1]['finished'])
        # Resuming downward motion confirms observed_roi_exit once without double counting.
        self.drive([(.30,1.09),(.29,1.12)])
        self.assertEqual(self.c.counts['下行直行']['Car'],1)
        self.assertEqual(len(self.c.events),1)
        # Also verify natural disappearance fallback via inferred_border_exit and cleanup.
        for p in [(.38,.34),(.36,.46),(.34,.55),(.32,.62),(.30,1.057)]:
            self.step(p,tid=2)
        for _ in range(7):
            self.step((.30,1.057),tid=2)
        self.step((.30,1.068),tid=2)  # unconfirmed observed_roi_exit (dy=0.011)
        self.assertFalse(self.c.states[2]['finished'])
        for y in (.97,.98,.99,1.00,1.01,1.03,1.05):
            self.step((.30,y),tid=2)  # inside ROI near border with dy>0.012, then leaves FOV
        for _ in range(25):
            self.step()
        self.assertEqual(self.c.counts['下行直行']['Car'],2)
        self.assertEqual(self.c.events[-1]['exit_kind'],'inferred_border_exit')
        self.assertNotIn(1,self.c.states)
        self.assertNotIn(2,self.c.states)

if __name__=='__main__':unittest.main()
