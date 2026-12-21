import unittest
from pathlib import Path
import numpy as np
import torch
from earmarkr_fit import normal,start,old,raw_weights,LOCK
from earmarkr_cases import course
from range_read import projected


class Scale(unittest.TestCase):
    def test_shift(self):
        x=torch.tensor([[9.,-3.,7.,2.,4.,1.,0.,-100.],[3.]*8])
        self.assertTrue(torch.equal(normal(x),normal(x+8)))
        self.assertTrue(torch.equal(normal(x)[1],torch.zeros(8)))
        self.assertTrue(torch.all(normal(x).square().mean(-1)<1.))
        w=projected((x-x.mean(-1,keepdim=True)).numpy(),"rms")
        self.assertTrue(np.allclose(normal(x).numpy(),w))

    def test_beginning(self):
        for i in (1,2,3):
            a,oa=old.start(i)
            b,ob=start(i)
            self.assertEqual(raw_weights(a),raw_weights(b))
            self.assertEqual(oa.state_dict(),ob.state_dict())
            x=torch.randn(12,96)
            p=torch.randn(12,8)
            self.assertTrue(torch.equal(a(x,p),b(x,p)))
            with torch.no_grad():
                a.shift.weight.uniform_(-.01,.01)
                b.shift.weight.copy_(a.shift.weight)
            self.assertFalse(torch.equal(a(x,p),b(x,p)))

    def test_overlap(self):
        h=Path.home()/"Documents"/"data"/"hybrid-circuit-v2"
        if not (h/"v2books/edition1/alphabet.json").exists():
            self.skipTest("requires the local vocabulary")
        practice,ordinary,held,tag=course(h)
        self.assertEqual(LOCK,tag)
        self.assertEqual(len(practice),768)
        self.assertEqual(len(held),16)
        self.assertFalse({x["hero"] for x in ordinary}&{x["hero"] for x in held})


if __name__=="__main__":
    unittest.main()
