"""Verify that the only signal replacement is the measured agreement."""
import inspect
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from types import SimpleNamespace
import torch
from fit_scriber import indices
from mirror import Mirror,optical
from optical_links import LocalInk
from paper_window import Pad
from reflect import Reflect,Measured,check_effect
from scriber import brightness
from scribe import Scribe


class Return(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        pad=Pad("cpu")
        cls.glyph=pad.atlas[:,indices(pad)].flatten(2)
        cls.net=SimpleNamespace()
        g=torch.Generator().manual_seed(7900117)
        cls.net.ink_projection=torch.randn(7,128,generator=g)
        cls.net.compress=lambda x:LocalInk.compress(cls.net,x)
        cls.net.known_ink=cls.net.compress(cls.glyph[:2].reshape(190,128)).reshape(2,95,8)
        # Force a faulty old recognition to make the independence visible.
        cls.net.read=lambda x:x.new_zeros(len(x),65)

    def test_single_virtual_change(self):
        baseline=inspect.getsource(Mirror.tick).replace("meter=optical(self,","meter=check_effect(self,st,")
        baseline=baseline.replace("=super().tick","=super(Mirror,self).tick")
        self.assertEqual(baseline,inspect.getsource(Measured.tick))
        mro=Reflect.mro()
        self.assertLess(mro.index(Scribe),mro.index(Measured))
        self.assertEqual(mro[mro.index(Measured)+1],Mirror)

    def test_untaught_equivalence(self):
        for i in range(4):
            size=95
            cell=self.glyph[i].clone()
            args=cell,cell.roll(7,0),torch.ones(size,1),torch.eye(65)[1:].repeat(2,1)[:size],torch.ones(size,1).bool()
            state=SimpleNamespace(recent=torch.zeros(size,512),extra_ink=torch.zeros(size,31,8))
            self.assertTrue(torch.equal(check_effect(self.net,state,*args),optical(self.net,*args)))

    def test_only_agreement_can_change(self):
        for i in (2,3):
            signal=self.glyph[i]
            light=.89-.75*signal
            data=self.net.compress(brightness(light))
            state=SimpleNamespace(recent=data[:64].flatten().expand(95,-1),
                                  extra_ink=data[64:].expand(95,-1,-1))
            args=light,light.roll(7,0),torch.full((95,1),.75),torch.eye(65)[1:].repeat(2,1)[:95],torch.ones(95,1).bool()
            actual=check_effect(self.net,state,*args)
            original=optical(self.net,*args)
            self.assertTrue(torch.equal(actual[:,[0,1,3]],original[:,[0,1,3]]))
            unfamiliar=(data[:,None,None]-self.net.known_ink[None]).square().sum(-1).amin((1,2))>.00001
            self.assertGreater(int(unfamiliar[:64].sum()),48)
            self.assertTrue(actual[:64,2][unfamiliar[:64]].bool().all())
            self.assertFalse(actual[64:,2].bool().any())
            self.assertFalse(check_effect(self.net,state,light,*args[1:3],args[3].roll(1,0),args[4])[:,2].bool().any())


if __name__=="__main__":
    unittest.main()
