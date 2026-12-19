"""No real window or camera is constructed by any of these tests."""
import unittest
from dataclasses import replace
import torch
import contract as io
from shadow_port import observe,marker_method,Drawing
import shadow_world as w
import shadow_scores as score


class TestRecording(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.scene=next(w.deck(1))
        cls.pixels=w.images(cls.scene)

    def frame(self,t,other=False):
        return w.recording(self.scene,self.pixels,t,other)

    def test_repack_and_time(self):
        a=self.frame(0)
        b=self.frame(0,True)
        one,stamp=observe(a,None)
        two,_=observe(b,None)
        self.assertNotEqual(a.origin,b.origin)
        self.assertNotEqual(a.image.stride(),b.image.stride())
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(one,two,strict=True)))
        self.assertTrue(torch.equal(one.cursor,self.scene.cursor))
        duplicate,_=observe(replace(self.frame(1),captured_ns=a.captured_ns),stamp)
        self.assertFalse(duplicate.fresh.item())
        self.assertAlmostEqual(duplicate.age.item(),.02)
        self.assertTrue(torch.equal(duplicate.pixels,one.pixels))
        with self.assertRaises(ValueError):
            observe(a,stamp)

    def test_validation(self):
        x=self.frame(0)
        for bad in (dict(image=x.image[:,:,:3]),dict(origin=(1.25,2)),
                    dict(captured_ns=x.time_ns+1),dict(channels="RGB"),
                    dict(origin=(5000,5000))):
            with self.assertRaises(ValueError):
                observe(replace(x,**bad),None)

    def test_offscreen_marker(self):
        update=marker_method()
        m=Drawing(1.25)
        pos=torch.tensor([[2.5,7.25]])
        command=io.Command(torch.tensor([True]),torch.tensor([[.25,-.25]]),None,None,None)
        for _ in range(32):
            self.assertEqual(m.show(update,pos,command),0.)
        self.assertEqual(len(m.trail_pts),30)
        self.assertEqual(m.trail_pts[-1],(3.4375,8.75))
        self.assertTrue(torch.equal(pos,torch.tensor([[2.5,7.25]])))

    def test_no_pass_for_origin_error(self):
        base=dict(arm="ordinary",located=True,found=True,actions=1,aligned=True,passed=True,
                  other=0,early=0,stale=0,applied=0,paired=1100,max_gap=0.)
        rows=[dict(base,i=i) for i in range(8)]
        self.assertTrue(score.tally(rows)["passed"])
        rows[0].update(located=False,passed=False)
        self.assertFalse(score.tally(rows)["passed"])
        rows[0].update(located=True,aligned=False)
        self.assertTrue(score.tally(rows)["passed"])
        rows[1].update(passed=False)
        self.assertFalse(score.tally(rows)["passed"])
