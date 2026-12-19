import unittest
import torch

import ocular
from ocular_scores import finger,counts


class MaskIdentity(unittest.TestCase):
    def test_body_footprint(self):
        x=torch.ones(3,3,48,128)
        w=ocular.mask(x,torch.tensor([[41.,104.],[0.,0.],[127.,127.]]))
        self.assertEqual((1-w).sum((1,2,3)).tolist(),[9,0,4])
        self.assertEqual(w[0,0,24,41],0)
        self.assertEqual(w[0,0,22,41],1)

    def test_any_hidden_value_is_ignored(self):
        g=torch.Generator().manual_seed(71)
        x=torch.rand(2,3,48,128,generator=g)
        k=torch.rand(1,1,11,11,generator=g)
        p=torch.tensor([[41.,104.],[91.,94.]])
        obs=x*ocular.mask(x,p)
        a=ocular.maps(x,k,p)
        b=ocular.maps(obs,k,p)
        for v,z in zip(a,b,strict=True):
            self.assertTrue(torch.equal(v,z))
            self.assertTrue(torch.isfinite(v).all())

    def test_no_edge(self):
        self.assertEqual(finger([.33,.03,.64]),0)
        self.assertEqual(finger([.25,.1,.65]),2)
        d=dict(kind=1,n=1,entries=[dict(focus=j,position="away",wanted=[0],
                                 signals=[[[1.,0.,0.]]*3]) for j in range(4)])
        self.assertEqual(counts(d,"ocular","away")["whole"],1)
        d["entries"][0]["signals"][0][2]=[.35,.65,0.]
        self.assertEqual(counts(d,"ocular","away")["wrong"],1)
