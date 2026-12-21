import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'utils'))
from match_aic21_moi import resample,score,choose

class TestMatch(unittest.TestCase):
    def setUp(self):
        self.ref=resample([[.1,.1],[.3,.1],[.4,.2]],24)
        self.track=resample([[.02,.1],[.1,.1],[.3,.1],[.4,.2],[.45,.25]],96)
    def test_forward(self):self.assertTrue(score(self.track,self.ref)[0])
    def test_reverse(self):self.assertFalse(score(self.track[::-1],self.ref)[0])
    def test_partial(self):self.assertFalse(score(resample([[.1,.1],[.2,.1]],96),self.ref)[0])
    def test_parallel_far(self):self.assertFalse(score(self.track+[0,.15],self.ref)[0])
    def test_ambiguous(self):self.assertEqual(choose(self.track,[{'path':self.ref,'moi_id':1},{'path':self.ref,'moi_id':2}])[1],'ambiguous')
    def test_stationary(self):
        with self.assertRaises(ValueError):resample([[0,0],[0,0]])
if __name__=='__main__':unittest.main()
