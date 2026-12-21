import unittest
import numpy as np
from core.scene_moi import resample
from core.online_scene_moi import OnlineSceneCounter


def obj(x,y,tid=1,cls=2,w=1000,h=1000):
    return [max(0,(x-.015)*w),max(0,(y-.025)*h),min(w,(x+.015)*w),min(h,y*h),tid,.9,cls,0]


def counter(roi=None,movement='straight',grace=10):
    roi=roi if roi is not None else [[.1,.1],[.9,.1],[.9,.7],[.1,.7]]
    points=np.array([[.4,.25],[.4,.65]])/np.sqrt(2)
    routes=[dict(moi_id=1,movement=movement,path=resample(points,24),points_query=[[.4,.25],[.4,.65]])]
    return OnlineSceneCounter(roi,routes,1000,1000,10,'corridor',grace)


def feed(c,ys,tid=1,x=.4,cls=2):
    for y in ys:c.update([obj(x,y,tid,cls)],(1000,1000,3))


def missing(c,n):
    for _ in range(n):c.update([],(1000,1000,3))

class TestOnlineScene(unittest.TestCase):
    def test_observed_exit(self):
        c=counter();feed(c,np.linspace(.15,.85,25));self.assertEqual(c.counts['straight']['Car'],1);self.assertEqual(c.events[0]['completion'],'observed_roi_exit');self.assertEqual(c.events[0]['event_frame'],c.events[0]['estimated_event_frame'])
    def test_repeat_id_no_double(self):
        c=counter();feed(c,np.linspace(.15,.85,25));feed(c,np.linspace(.15,.85,25));self.assertEqual(len(c.events),1)
    def test_no_future_at_eof(self):
        c=counter([[0,0],[1,0],[1,1],[0,1]]);feed(c,np.linspace(.15,.99,25));c.finish();self.assertEqual(len(c.events),0);self.assertEqual(c.results[1]['status'],'right_censored_at_end')
    def test_delayed_inference(self):
        c=counter([[0,0],[1,0],[1,1],[0,1]],grace=10);feed(c,np.linspace(.15,.99,25));missing(c,9);self.assertEqual(len(c.events),0);missing(c,1);self.assertEqual(len(c.events),1);self.assertEqual(c.events[0]['completion'],'inferred_image_edge_exit');self.assertGreater(c.events[0]['event_frame'],c.events[0]['estimated_event_frame'])
    def test_reappearance_before_grace(self):
        c=counter([[0,0],[1,0],[1,1],[0,1]],grace=10);feed(c,np.linspace(.15,.99,25));missing(c,5);feed(c,[.90,.88,.85]);self.assertEqual(len(c.events),0)
    def test_central_loss(self):
        c=counter();feed(c,np.linspace(.2,.55,20));missing(c,10);self.assertEqual(c.results[1]['status'],'lost_or_not_completed');self.assertEqual(len(c.events),0)
    def test_other(self):
        c=counter(movement='other');feed(c,np.linspace(.15,.85,25));self.assertEqual(c.results[1]['status'],'other_movement');self.assertEqual(len(c.events),0)
    def test_two_wheel(self):
        c=counter();feed(c,np.linspace(.15,.85,25),cls=3);c.finish();self.assertEqual(len(c.results),0)
    def test_truck(self):
        c=counter();feed(c,np.linspace(.15,.85,25),cls=7);self.assertEqual(c.counts['straight']['Truck'],1)
    def test_never_in_roi(self):
        c=counter();feed(c,np.linspace(.15,.85,25),x=.97);missing(c,10);self.assertEqual(c.results[1]['status'],'never_in_roi')
    def test_render(self):
        c=counter();feed(c,np.linspace(.15,.85,25));a=c.annotate(np.zeros((480,640,3),dtype=np.uint8));self.assertEqual(a.shape,(480,640,3));self.assertGreater(a.sum(),0)
    def test_duplicate_id(self):
        c=counter();with_row=obj(.4,.3)
        with self.assertRaises(ValueError):c.update([with_row,with_row],(1000,1000,3))
    def test_empty_1d_none_and_7col_tracks(self):
        c=counter()
        c.update(None,(1000,1000,3))
        c.update(np.array([],dtype=float),(1000,1000,3))
        c.update(np.empty((0,7),dtype=float),(1000,1000,3))
        self.assertEqual(c.frames,3)
        for y in np.linspace(.15,.85,25):
            row7=obj(.4,y)[:7]
            c.update(np.asarray([row7],dtype=float),(1000,1000,3))
        self.assertEqual(c.counts['straight']['Car'],1)
        with self.assertRaises(ValueError):
            c.update(np.ones((7,),dtype=float),(1000,1000,3))
        with self.assertRaises(ValueError):
            c.update(np.ones((1,6),dtype=float),(1000,1000,3))

if __name__=='__main__':unittest.main()
