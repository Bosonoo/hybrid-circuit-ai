import unittest
import torch
import numpy as np

from lightbox_fit import new,inputs,batch,count,SEED,rate
from lightbox_cell import Light,Projection
from keyway_cell import align,normal


class Visual(unittest.TestCase):
    def test_local(self):
        a,_=new(2,"local")
        b,_=new(2,"scrambled")
        self.assertEqual(count(a),count(b))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters(),strict=True)))
        self.assertTrue(torch.equal(a.order,b.order.sort().values))
        x=torch.rand(8,128)
        self.assertFalse(torch.equal(a(x),b(x)))
        self.assertTrue(torch.equal(a(x[:,b.order]),b(x)))

    def test_interface(self):
        a,_=new(1,"local")
        x=np.random.default_rng(74).integers(0,256,(22,16,8),dtype=np.uint8)
        x[0]=0
        v=a(torch.from_numpy(normal(x))).argmax(-1).numpy()
        self.assertTrue(np.array_equal(v,align(Projection(a),255-x)))

    def test_same_data(self):
        def pairs():
            bank=torch.rand(74,95,16,8,generator=torch.Generator().manual_seed(62))
            return batch(bank,torch.Generator().manual_seed(SEED))
        x,y=pairs()
        u,w=pairs()
        self.assertTrue(torch.equal(u,x) and torch.equal(y,w))
        self.assertTrue(rate(1)<rate(100)>rate(1600)>0)
        self.assertTrue(torch.isfinite(x).all() and y.max()<95)


if __name__=="__main__":
    unittest.main()
