"""The physical mark controls the lens. The examiner cannot specify its response."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from fit_kernel import endpoints,solve
from kernel_view import observe,strength,profile
from kernel_probe import view
import paper_window as w
import pane_trial as p
import device_clock as clock
import tensor_clock as timer
import contract as io


class Optics(unittest.TestCase):
    def test_blend_uses_polarity(self):
        g=torch.Generator().manual_seed(41)
        a=profile(torch.rand(4,16,16,generator=g))
        b=profile(torch.rand(4,16,16,generator=g))
        b=profile(a+.08*b)
        fraction=torch.tensor([.2,.6,.7,.8])
        data=a+(b-a)*fraction[:,None]
        source=torch.stack((a,b),1)
        self.assertTrue(torch.allclose(strength(data,source),fraction,atol=1.e-5))
        self.assertTrue(torch.equal(strength(data,source),strength(-data,source)))
        self.assertTrue(torch.isfinite(strength(torch.zeros_like(a),source)).all())

    def test_photometry_on_new_strips(self):
        g=torch.Generator().manual_seed(451)
        lines=torch.rand(512,128,generator=g)
        marker=w.Pad("cpu").light
        for k in (20,24):
            taps,error=solve(lines,k)
            self.assertLess(error,.01)
            self.assertEqual(taps.shape,(128,7))
            self.assertTrue(torch.allclose(taps.sum(1),torch.ones(128),atol=1.e-5))
            ref=endpoints(g,marker,k)
            face=.1+.75*torch.rand(2,128,128,generator=g)
            face[:,:16,16:32]=.1+.75*marker
            face[0]=1.-face[0]
            for method in ("bilinear","bicubic","smooth"):
                raw,_=view(face,k,method)
                x=observe(raw,torch.full((2,),k))
                weights=strength(x,ref[None].expand(2,-1,-1))
                self.assertTrue(weights.isfinite().all())
                if method=="bicubic":
                    self.assertGreater(weights.min(),.85)
                if method=="bilinear":
                    self.assertLess(weights.max(),.15)

    def test_unseen_optics_and_placement_are_independent(self):
        for zoom in ("125","150"):
            normal=p.classify("smooth"+zoom)
            twins=p.classify("duplicate_smooth"+zoom)
            self.assertEqual(set(normal)-set(twins),{"single"})
            self.assertIn("smooth",twins)
            self.assertIn("duplicate",twins)
            self.assertIn("duplicate_smooth"+zoom,p.NEG)
            self.assertNotIn("smooth"+zoom,p.NEG)


class Monitoring(unittest.TestCase):
    def test_nonfinite_state_voltage_movement(self):
        value=torch.zeros(2)
        invalid=torch.tensor([float("inf"),float("nan")])
        self.assertTrue(clock.finite((value,),value,(value,(value,))))
        self.assertFalse(clock.finite((invalid,),value,(value,)))
        self.assertFalse(clock.finite((value,),invalid,(value,)))
        self.assertFalse(clock.finite((value,),value,(value,(invalid,))))

    def test_stop_before_pacing_any_wrong_device(self):
        b=io.rest(torch.ones(1,2))
        good=io.Command(torch.zeros(1,dtype=torch.bool),b.displacement,b.buttons,b.keys,torch.zeros(1))
        timer.paced_guard(good)
        for k in ("buttons","keys","wheel"):
            with self.assertRaises(RuntimeError):
                timer.paced_guard(good._replace(**{k:torch.ones_like(getattr(good,k))}))
        with self.assertRaises(FloatingPointError):
            timer.paced_guard(good._replace(velocity=torch.full_like(good.velocity,float("nan"))))


if __name__=="__main__":
    unittest.main()
