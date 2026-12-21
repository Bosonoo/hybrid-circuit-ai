"""REBOUND state invariants and the teaching loss without trained writers."""
import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rebound_cases import assign,order,chosen,BATCH,UPDATES,PHOTOS,VERSIONS
from rebound_cell import Bounce,Drive,Context,correct,context,loss,RANGE,FIELD,STEPS,CHANNELS
from surpriser_cell import Competition
from rebound_fit import start


class ReturnTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.reader=Competition().requires_grad_(False)

    def state(self):
        y=torch.randn(2,FIELD)
        p,_=self.reader.at(y)
        return ((torch.randn(2,4),),(torch.randn(2,4,192),torch.randn(2,STEPS,CHANNELS),
               torch.ones(2),torch.zeros(2,dtype=torch.long),y,p))

    def test_clean(self):
        a,b=self.state(),self.state()
        signal,p,z=context(self.reader,a,b)
        for v in VERSIONS:
            m=Bounce(v)
            fresh=correct(m,signal,b)
            for i,(x,y) in enumerate(zip(fresh[-1],b[-1],strict=True)):
                assert torch.equal(x,y)
                if i!=1:
                    assert x is y
            assert fresh[0] is b[0]
            with torch.no_grad():
                m.back.weight.uniform_(-3.,3.)
            shift=m(signal)
            assert shift.abs().max()<=RANGE and shift.abs().mean()>0

    def test_inputs(self):
        s=Context(torch.randn(2,STEPS,CHANNELS),torch.randn(2,STEPS,CHANNELS),torch.randn(2,FIELD))
        for v in VERSIONS:
            m=Bounce(v)
            with torch.no_grad():
                m.back.weight.fill_(.25)
            self.assertEqual(torch.equal(m(s),m(s._replace(before=0*s.before))),v=="second")
            self.assertEqual(torch.equal(m(s),m(s._replace(after=0*s.after))),v=="raw")

    def test_training(self):
        cue,p,z=context(self.reader,self.state(),self.state())
        y=torch.randint(8,400,(2,STEPS))
        y[:,-1]=3
        t=Drive(z,p,*cue,y)
        for v in VERSIONS:
            m=Bounce(v)
            raw=torch.arange(2)
            c,d=loss(self.reader,m,t,raw,raw.flip(0))
            c.backward()
            assert not d.any() and torch.isfinite(c)
            assert m.back.weight.grad.abs().max()>0 and not m.contact.weight.grad.any()

    def test_order(self):
        for i in (1,2,3):
            seq=order(i)
            assert len(seq)==BATCH*UPDATES
            assert sorted(seq)==sorted(list(range(PHOTOS))*32)
            for j,q in enumerate(assign(i)):
                assert j%6==q%6 and q!=j and chosen(j//6)==chosen(q//6)


if __name__=="__main__":
    unittest.main()
