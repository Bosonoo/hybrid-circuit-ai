from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from almanac_cell import Timeline,LIGHT,WIDTH,output
from almanac_run import comparisons
from codicil import extend,score,exchange,paired,BOOK,CONTROL,COLS,CONDITIONS


class Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8217)
        torch.set_num_threads(1)
        self.net=Timeline().eval().requires_grad_(False)

    def test_hold_and_trace(self):
        x=torch.randn(2,5,LIGHT)
        m=torch.rand(2,5)>.3
        s=torch.randn(2,6,WIDTH)
        t=self.net.receive(x,m,s)
        path,g=extend(self.net,x,m,s,trace=True)
        self.assertTrue(torch.equal(t,path[-1]))
        self.assertTrue(torch.equal(g[~m],torch.zeros_like(g[~m])))
        a=extend(self.net,x,m,s,BOOK)
        self.assertTrue(torch.equal(a[:,:4],s[:,:4]))
        self.assertTrue(torch.equal(a[:,4:],t[:,4:]))
        b=extend(self.net,x,m,s,CONTROL)
        self.assertTrue(torch.equal(b[:,:4],t[:,:4]))
        self.assertTrue(torch.equal(b[:,4:],s[:,4:]))
        self.assertTrue(torch.equal(exchange(a,b,BOOK),t))
        self.assertTrue(torch.equal(exchange(b,a,BOOK),s))

    def test_margin_at_tie(self):
        z=torch.zeros(2,4,6)
        z[:,0,1]=1
        z[:,1,2]=2
        z[:,1,3]=2
        z[:,2,3]=3
        s=torch.tensor([[-1.,-1.,-1.,0.,2.],[-1.,-1.,1.,-1.,0.]])
        go=torch.tensor([0.,5.])
        target=torch.tensor([[1,3,1,2,3,-1]]*2)
        u=score((z,s,go,None),target)
        a,b=[dict(zip(COLS,r,strict=True)) for r in u.tolist()]
        self.assertEqual((a["exact"],a["end_margin"],a["m1"],a["r1"]),(1,0,0,2))
        self.assertEqual((b["exact"],b["end_margin"],b["b"],b["three"]),(0,-1,1,0))

    def test_paired(self):
        k=3
        q=6*k
        x=torch.randn(k,4,LIGHT)
        y=torch.randn(q,4,LIGHT)
        obs=(x,torch.ones(k,4,dtype=torch.bool),y,torch.ones(q,4,dtype=torch.bool))
        extra=(y[:,:1],obs[3][:,:1])
        labels=torch.tensor([[int(j%6==4),3,1,2,3,-1] for j in range(q)])
        rail=torch.randn(20,WIDTH)
        for arm in ("local","across"):
            baseline=comparisons(self.net,obs,rail,arm)
            out=paired(self.net,rail,arm,obs,extra,labels,baseline)
            self.assertEqual(tuple(out["results"]),CONDITIONS)
            self.assertEqual(len(out["trace"]),3*k*5)


if __name__=="__main__":
    unittest.main()
