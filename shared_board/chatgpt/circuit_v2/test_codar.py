import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from codar_fit import Relative,relative,new_region,DeskRegion,raw_weights,SEAL,SLOPE
from coda_fit import new_region as earlier
from codar_cases import material,sig


class Boundary(unittest.TestCase):
    def test_initial(self):
        p=DeskRegion()
        a=new_region(p,1)
        b=earlier(p,1)
        self.assertEqual(raw_weights(a),raw_weights(b))
        self.assertEqual(sum(x.numel() for x in a.parameters()),76842)
        self.assertEqual(len(a.rest(1)),len(b.rest(1)))
        self.assertEqual(a.mix.weight.count_nonzero(),0)

    def test_local(self):
        net=Relative()
        x=torch.randn(4,12,16,requires_grad=True)
        values=torch.randn_like(x,requires_grad=True)
        gate=torch.randn(4,12,1,requires_grad=True)
        v=relative(x,values,gate,net.alphabet[3],net.delay,net.causal)
        p=(SLOPE*(x*net.alphabet[3]).mean(-1)).softmax(-1)
        for j in range(12):
            reference=x[:,j]+sum(p[:,s,None]*gate[:,j-s]*(values[:,j-s]-x[:,j]) for s in range(j+1))
            torch.testing.assert_close(v[:,j],reference)
        v.square().mean().backward()
        for a in (x,values,gate):
            self.assertTrue(torch.isfinite(a.grad).all() and a.grad.abs().sum()>0)

    def test_length(self):
        net=Relative()
        u=net.alphabet[3]
        for length in range(1,9):
            base=torch.zeros(1,12,16)
            base[0,length]=u
            wave=torch.randn_like(base)
            result=relative(base,wave,torch.ones(1,12,1),u,net.delay,net.causal)
            torch.testing.assert_close(result[0,:length],base[0,:length],atol=1e-5,rtol=0)
            torch.testing.assert_close(result[0,length:],wave[0,:12-length],atol=2e-5,rtol=0)

    def test_deck(self):
        trials,_,_,info=material(Path.home()/"Documents/data/hybrid-circuit-v2")
        self.assertEqual(sig(info),SEAL)
        self.assertEqual([len(v) for v in trials.values()],[24,12,12])
