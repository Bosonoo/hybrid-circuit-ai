"""WHOLEWORD has no target channel. These tests precede fitting."""
from pathlib import Path
import os
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from wholeword_cell import (Region,pack,words,hear,Stream,FEATURE,VALUE,CHANNELS,STEPS,ROWS,
                            VARIANTS,signs,contacts)
from wholeword_course import (lessons,check_parent,target,open_body,definitions,batches,
                            currents,proof)
from wholeword_train import build,teach,order,raw_weights,config
from wholeword_cases import MODELS,TRAIN
from galley_run import state_distance,replay
from firstsound_scores import prefix_needed

R=Path(os.environ["CIRCUIT_V2_HOME"])


class Whole(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tests,cls.train,cls.lock=definitions(R)

    def test_letters(self):
        book=signs()
        assert torch.unique(book,dim=0).shape==(4096,16)
        assert ((book==1.)|(book==-1.)).all()
        for k in range(0,4096,128):
            assert torch.equal((book[k:k+128]@book.T).argmax(1),torch.arange(k,k+128))
        assert prefix_needed([2,1,1])==1 and prefix_needed([2,1,2])==-1
        assert prefix_needed([1,1,1])==0 and prefix_needed([1,2,1])==2

    def test_exposure(self):
        for i in (1,2,3):
            n,op=build("local",i)
            g,o=build("protect",i)
            assert proof(order(i))==proof(order(i))
            assert raw_weights(n)==raw_weights(g)
            assert (torch.bincount(order(i).flatten())==16).all()

    def test_locality(self):
        for v in VARIANTS:
            a,_=build(v,1)
            z=torch.randn(12,FEATURE)
            count=torch.tensor([[0,2,4],[3,2,1]])
            x=pack(z,count)
            f,c,d=a.exchange(x)
            initial=a.initial(2)
            one=a(x)
            assert torch.equal(c[0,0],torch.ones(ROWS)) and not d[0,0].any()
            assert x.prev[0]==-1 and x.next_[1]==-1 and x.prev[2]==-1 and x.next_[5]==-1
            # Change every contact of the other history, and the first
            # history's final line. Its earlier writes must remain identical.
            z1=z.clone()
            z1[2:]+=1.
            u,k,b=a.exchange(pack(z1,count))
            assert torch.equal(c[0,:2],k[0,:2]) and torch.equal(d[0,:2],b[0,:2])
            before=z.clone()
            before[6:]*=-1.
            assert torch.equal(one.bank[0],a(pack(before,count)).bank[0])
            assert torch.equal(initial,a.initial(2))

    @torch.no_grad()
    def test_controls(self):
        for m in MODELS:
            reader,port,identity=open_body(R,m,1)
            assert raw_weights(reader.net)==identity["sha256"]
            check_parent(reader,port)
            rows=self.tests["fresh_name_delay"]
            a=Region("protect")
            for r in rows:
                for line in r["turns"]:
                    units,_,_,_=words(port,currents(line))
                    assert units==reader.tokens(line)
            first=batches([z["turns"][0] for z in rows[:12]])
            h,s=hear(reader.net,a,port,first)
            saved=Stream(*replay(tuple(s)))
            later=batches([r["turns"][1] for r in rows[:12]])
            h1,s1=hear(reader.net,a,port,later,s)
            h2,s2=hear(reader.net,a,port,later,saved)
            assert torch.equal(h1,h2) and state_distance(s1.parent,s2.parent)==0.
            assert all(torch.equal(q,r) for q,r in zip(s1[1:],s2[1:],strict=True))
            with self.assertRaises(ValueError):
                hear(reader.net,a,port,batches(["a","A different document."]),Stream(
                      s1.parent,s1.bank[:2],s1.active[:2],s1.opening[:2],s1.phase[:2]))
            for t in range(13):
                guess=a.logits(h1,s1)
                if t==12:
                    assert torch.equal(h1.log_softmax(-1),guess)
                assert torch.isfinite(guess).all()
                assert torch.allclose(guess.exp().sum(1),torch.ones(len(guess)),atol=2.e-5)
                h1,s1=a.step(reader.net,guess.argmax(1),s1)
                assert torch.equal(s1.bank,s2.bank) and torch.equal(s1.active,s2.active)
            assert raw_weights(reader.net)==identity["sha256"]

    def test_packed(self):
        reader,port,meta=open_body(R,"barebriefbase",1)
        items=[self.train[j] for j in (7,8,9,10,1565,1764,1989,2285,2399,2495,3060,3000)]
        data,measured=lessons(reader,port,items)
        # The practice code sees turns. The entire name and permission
        # fields can be swapped without changing one input voltage.
        alt=[dict(r,field=-1,target="") for r in items]
        other,_=lessons(reader,port,alt)
        assert torch.equal(data.values,other.values) and not torch.equal(data.goal,other.goal)
        xx,yy=data.get(torch.arange(len(items)))
        for variant in VARIANTS:
            net,_=build(variant,1)
            stats=net(xx)
            loss,m=teach(net,data,torch.arange(len(items)))
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
                      for p in net.parameters())
            for j,item in enumerate(items):
                s=None
                for k,line in enumerate(item["turns"]):
                    h,s=hear(reader.net,net,port,[currents(line)],s,k+1==len(item["turns"]))
                torch.testing.assert_close(s.bank[0],stats.bank[j],atol=5.e-5,rtol=5.e-5)
                torch.testing.assert_close(s.active[0],stats.active[j],atol=5.e-5,rtol=5.e-5)
                torch.testing.assert_close(s.opening[0],stats.gate[j],atol=5.e-5,rtol=5.e-5)


if __name__=="__main__":
    unittest.main()
