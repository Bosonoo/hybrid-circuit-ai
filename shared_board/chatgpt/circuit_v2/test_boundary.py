import unittest
import torch
from types import SimpleNamespace
import numpy as np
import chime
from chime_boundary import Boundary,pair_index,refine,WEIGHT,MARGIN


class TestContact(unittest.TestCase):
    def test_nearest_tie(self):
        times=np.array([[0,20,190,210,220],[0,20,90,100,200]])
        task=SimpleNamespace(ms=times,starts=np.array([[0,1],[0,1]]),digits=np.ones((2,2),int))
        a,b=pair_index(task)
        self.assertEqual(a[1].tolist(),[2,4])
        self.assertEqual(b[0].tolist(),[0])
        self.assertEqual(b[1].tolist(),[4])

    def test_convex_loss(self):
        random=torch.Generator().manual_seed(102)
        x=torch.randn(61,25,generator=random,dtype=torch.double)
        x[:,-1]=1.
        centre=torch.randn(25,generator=random,dtype=torch.double)*.01
        signed=x.clone()
        signed[::2]*=-1
        gram=x.T@x
        out,m=refine(centre,gram,signed)
        self.assertLess(m["after"],m["before"])
        original=x@(out-centre)
        spread=x.var(0,unbiased=False)
        objective=original.square().mean()+chime.RIDGE*(spread*(out-centre).square()).sum()
        objective+=WEIGHT*(MARGIN-signed@out).relu().square().mean()
        self.assertAlmostEqual(float(objective),m["after"],places=12)

    def test_intercept_free(self):
        old=torch.ones(1,dtype=torch.double)
        out,m=refine(old,old[:,None]*8,-old[:,None].expand(8,1))
        self.assertAlmostEqual(out.item(),(1.-WEIGHT*MARGIN)/(1.+WEIGHT))
        self.assertEqual(m["rows"],8)
