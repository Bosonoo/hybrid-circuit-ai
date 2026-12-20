"""Checks for signed, time-varying writes before inspecting any fitted subjects."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from filament_trace import observer,terms,read,modify,outside,EPS,err
from book_rivet import Rivet
from refrain_cell import Refrain


class TestFilament(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7199)
        torch.set_num_threads(1)

    def test_terms(self):
        h=torch.tensor([[[.5,.9],[0.,.25],[.3,.5]]])
        b=torch.tensor([[[-.5,.1],[1.,-.75],[-.7,.5]]])
        old,f=terms(h,b)
        err(old,torch.tensor([[0.,.1125]]))
        err(f,torch.tensor([[[0.,.0125],[.3,-.375],[-.7,.5]]]))

    def trial(self,kind,offset):
        net=kind("small",False).eval().requires_grad_(False)
        w=torch.tensor([[0,1,11,39,12,84,3],[0,0,1,47,50,181,3]])
        ask=torch.tensor([[1,32,3,2],[1,940,3,2]])
        tok=torch.tensor([[54],[71]])
        start=net.initial(2)
        start[-offset][0].uniform_(-.85,.85)
        target=torch.tensor([[0,0,1,1,0,0,0],[0,0,0,0,1,0,0]],dtype=torch.bool)
        z=outside(target,w>=8)
        assert not (z&target).any() and torch.equal(z.sum(1),target.sum(1))
        y,after=net(w,start)
        with observer(net) as steps:
            logits,s=net(w,start)
            _,p=net(ask,s)
            _,t=net(tok,p)
        assert len(steps)==3
        assert torch.equal(logits,y) and "deposit" not in vars(net)
        assert all(torch.equal(c,e) and torch.equal(d,f)
                   for (c,d),(e,f) in zip(s,after,strict=True))
        assert not steps[0]["h"][:,0].any()
        assert not steps[2]["b"].any()
        m,stats,a=read(steps[:1],target)
        assert stats["initial"].eq(0).all()
        _,post,_=read(steps[1:2],ask>=8)
        assert (post["initial"]>0).all()
        early,seen,_=read(steps[:2],target)
        late,dec,_=read(steps,target,torch.tensor([11,12]))
        assert (seen["survival"]<=stats["survival"]+1.e-7).all()
        err(late,early)
        err(seen["echo"][:1],dec["echo"][:1])
        copy,count=modify(s,offset,m,m)
        assert count==[0,0] and torch.equal(s[-offset][0],copy[-offset][0])
        altered,count=modify(s,offset,m,m+5.)
        assert count==[6144,6144] and altered[-offset][0].eq(1.).all()
        if offset==2:
            assert altered[-1] is s[-1]
        # A fresh start in a nonempty state must cancel every old contribution.
        with observer(net) as cut:
            _,new=net(w,t)
        _,reset,_=read(cut,target)
        assert reset["initial"].eq(0).all()
        assert torch.equal(new[-offset][0],s[-offset][0])

    @torch.inference_mode()
    def test_one(self):
        self.trial(Rivet,1)

    @torch.inference_mode()
    def test_two(self):
        self.trial(Refrain,2)

    def test_wrong(self):
        with self.assertRaises(AssertionError):
            err(torch.zeros(1),torch.full((1,),EPS*2))


if __name__=="__main__":
    unittest.main()
