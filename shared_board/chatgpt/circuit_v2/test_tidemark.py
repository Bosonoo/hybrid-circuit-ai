"""Check identity, spending, immutability and matched episode structure."""
import unittest
import torch

from book_rivet import Rivet
from tidemark_cell import settle,respond,CAP
from tidemark_cases import works,CAST,LABELS,prefix
from galley_run import state_distance


class Test(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1051)

    def test_zero(self):
        w=torch.zeros(11,32,192)
        x=torch.randn(11,32)
        for bank,drive in ((w,x),(torch.randn_like(w),x*0)):
            e,c=settle(bank,drive)
            self.assertEqual(e.abs().max().item(),0.)
            self.assertEqual(c.max().item(),1)

    def test_charges(self):
        z=torch.randn(12,32,192)
        x=torch.randn(12,32)
        old=z.clone()
        v,c=settle(z,x)
        self.assertTrue(torch.equal(old,z))
        y,k=settle(z,x,c)
        self.assertTrue(torch.equal(c,k))
        self.assertTrue(torch.equal(v,y))
        forced=1+torch.arange(12)%4
        _,count=settle(z,x,forced)
        self.assertTrue(torch.equal(forced,count))
        for j in range(12):
            a,_=settle(z[j:j+1],x[j:j+1],c[j:j+1])
            torch.testing.assert_close(v[j:j+1],a,atol=2.e-6,rtol=2.e-5)

    @torch.inference_mode()
    def test_neutral(self):
        model=Rivet("small",False)
        torch.nn.init.normal_(model.couple.weight,std=.03)
        x=torch.randint(8,140,(12,13))
        x[:,:2]=torch.tensor([0,1])
        x[:,-1]=3
        _,s=model(x)
        saved=s[-1][0].clone()
        for sym in (2,91,10,3):
            y=x[:,:1].clone().fill_(sym)
            ref,last=model(y,s)
            a,b,n=respond(model,y,s,torch.ones(12,dtype=torch.long))
            self.assertTrue(torch.equal(ref[:,0],a))
            self.assertEqual(state_distance(b,last),0.)
            other,extra,k=respond(model,y,s,None)
            self.assertTrue(torch.equal(saved,extra[-1][0]))
            self.assertTrue(torch.equal(saved,s[-1][0]))
            self.assertTrue(torch.equal(saved,b[-1][0]))
            self.assertTrue(bool(((k>=1)&(k<=CAP)).all()))
            s=b

    def test_contrasts(self):
        rows=list(works())
        self.assertEqual(len(rows),96)
        for i,person in enumerate(CAST):
            r=rows[8*i:8*i+8]
            for j,key in enumerate(LABELS):
                self.assertEqual(r[j]["kind"],key)
                self.assertEqual(r[j]["before"][:2],r[j+4]["before"][:2])
                self.assertEqual(r[j]["ask"],r[j+4]["ask"])
                self.assertEqual(r[j]["truth"]==r[j+4]["truth"],j!=3)


if __name__=="__main__":
    unittest.main()
