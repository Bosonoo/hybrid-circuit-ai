"""Boundary arithmetic and masking. These are artificial voltages."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from wordend_cell import limit,info,STOP


def one(p,q,w,hidden=False):
    x=torch.tensor(p).double()
    y=torch.tensor(q).double()
    mask=torch.ones_like(x,dtype=torch.bool)
    mask[0]=not hidden
    z=(1-w)*x+w*y
    g=torch.logit(torch.tensor((w+1.)/2.))
    return info(x.log(),y.log(),z.log(),mask,1.,g,torch.tensor(-40.),y[3].log(),w)


class Test(unittest.TestCase):
    def test_bound(self):
        p=torch.tensor([.7,.1,.1,.1]).double()
        q=torch.tensor([.1,.1,.1,.7]).double()
        mask=p.bool()
        self.assertAlmostEqual(limit(p,q,mask),.5)
        self.assertEqual(limit(q,p,mask),-1)
        for w in (.39,.51):
            r=one(p.tolist(),q.tolist(),w)
            self.assertEqual(r["stop"],int(w>.5))
            self.assertFalse(r["suppress_end"])

    def test_all_competitors(self):
        x=torch.tensor([.52,.4,.06,.02]).double()
        y=torch.tensor([.01,.48,.01,.50]).double()
        # The closest rival at the tie is not the writer's original favourite.
        self.assertAlmostEqual(limit(x,y,x.bool()),.95,places=6)
        z=one(x.tolist(),y.tolist(),.75)
        self.assertFalse(z["beyond"])
        self.assertFalse(z["stop"])
        self.assertTrue(z["zero_change"])

    def test_mask(self):
        x=[.92,.04,.01,.03]
        y=[.05,.13,.02,.80]
        z=one(x,y,.05,True)
        self.assertEqual((z["blocked"],z["stop"],z["native_blocked"]),(1,1,1))
        self.assertAlmostEqual(z["boundary"],1./68.,places=6)
        self.assertAlmostEqual(z["writer_printable"],.08)

    def test_shared_stop(self):
        a=[.1,.2,.1,.6]
        r=one(a,a,.7)
        self.assertEqual((r["stop"],r["oppose"],r["body_end"]),(1,0,1))
        self.assertTrue(r["suppress_change"])
        self.assertFalse(r["zero_change"])


if __name__=="__main__":
    unittest.main()
