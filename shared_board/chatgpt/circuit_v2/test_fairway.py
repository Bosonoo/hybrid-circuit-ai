"""Check all return sites and negative controls without learned answers."""
from pathlib import Path
import sys, unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fairway_cell as cell
from fairway_cell import torch,WIDTH,BITS,ADDR,old


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(291330)
        self.x=torch.rand(5,15,BITS)*2.-1.
        self.line=torch.eye(17)[:4]
        self.prime=torch.rand(5,17)
        self.order=torch.tensor([[.1,.1,.5,.3],[.1,.1,.3,.5],[.6,.1,.2,.1],
                                 [.3,.5,.1,.1],[.2,.2,.2,.4]]).log()
        self.steps=torch.tensor([1,4,0,0,0])
        self.tape=torch.randn(5,ADDR+WIDTH*BITS+BITS)

    def drive(self,obj):
        return obj(self.x,self.prime,self.line,self.order,self.steps,self.tape,"joint")

    def test_legacy(self):
        for x,base in (("direct","coupled"),("boost","both")):
            y=cell.Return(x)
            a=self.drive(y)
            b=self.drive(old.Return(base))
            self.assertTrue(all(torch.equal(p,q) for p,q in zip(a,b,strict=True)))
            self.assertRaises(AssertionError,self.drive,y)
            self.assertIs(old.parent.offer,old.ORIGINAL)

    def test_factor(self):
        direct=cell.Return("direct")
        pair=cell.Return("group")
        a,b,c,d=self.drive(direct)
        x,y,z,w=self.drive(pair)
        self.assertTrue(torch.equal(c,z) and torch.equal(w,d))
        self.assertTrue(torch.equal(a[2:],x[2:]) and torch.equal(b[2:],y[2:]))
        self.assertTrue(torch.equal(a[:,:WIDTH],x[:,:WIDTH]))
        self.assertTrue(torch.equal(a[:,WIDTH*2:],x[:,WIDTH*2:]))
        self.assertFalse(torch.equal(a,x)or torch.equal(b,y))
        self.assertTrue(torch.allclose(d[:2],torch.full((2,1),.16)))
        self.assertTrue(torch.allclose(pair.new[:2],torch.full((2,1),.63)))
        self.assertTrue(torch.equal(pair.new[2:],d[2:]))

    def test_opposite(self):
        self.steps.fill_(2)
        self.order.fill_(0.)
        out=cell.Return("group")
        values=self.drive(out)
        self.assertTrue(torch.equal(out.new,values[-1])and (out.new==0).all())
        self.order[:,-1]=100.
        out=cell.Return("group")
        self.drive(out)
        self.assertTrue((out.new==1).all())

    def test_sum(self):
        pairs=torch.tensor([[.05,.1,.67,.18],[.1,.05,.51,.34]]).log()
        share=torch.tensor([[.4],[.1]])
        both=cell.strength(share,pairs,torch.ones(2),"group")
        self.assertTrue(torch.allclose(both,torch.full_like(share,.85**2-.1**2)))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
