"""The source signal is attached only to the loss on the final read."""
from pathlib import Path
from unittest import TestCase
import unittest
import os
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from citation_fit import (cases,MODELS,lessons,VARIANTS,order,build,teach,ordinary,
                 observe,attribution,raw_weights,SOURCE,EPS,update,open_body)
from wholeword_course import target

ROOT=Path(os.environ["CIRCUIT_V2_HOME"])


class Base(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.alt,cls.exam,practice,lock,_=cases(ROOT)
        cls.course=[practice[i] for i in [*range(8),*range(1536,1548),*range(2304,2308)]]
        cls.reader,port,_=open_body(ROOT,MODELS[1],1)
        cls.tape,_=lessons(cls.reader,port,cls.course)

    def test_branches(self):
        assert sum(map(len,self.alt.values()))==168
        for index in range(24):
            group=[self.alt[q][index] for q in ("apply","beside","consider","neighbor")]
            assert group[0]["expected"]!=group[2]["expected"] and group[1]["expected"]==group[3]["expected"]
            assert group[0]["turns"][::2]==group[2]["turns"][::2]
            for z in group:
                encoded=self.reader.tokens(z["expected"])+[3]
                assert len(encoded)<=12
        for q,g in self.alt.items():
            for z in g:
                assert self.reader.decode(self.reader.tokens(z["expected"]))==z["expected"]

    def test_exposure(self):
        ids=torch.arange(len(self.course))
        x,y=self.tape.get(ids)
        for v in VARIANTS:
            model,_=build(v,1)
            identical=model(x)
            watched,w,h=observe(model,x)
            assert all(torch.equal(a,b) for a,b in zip(identical,watched,strict=True))
            power,drift,mask=attribution(model,x,y,watched,w,h)
            assert not mask[:,-1].any() and drift<EPS
            assert int(mask.sum())==20 and (power[-4:]==0).all()
            with self.assertRaises(AssertionError):
                attribution(model,x,y.roll(1,0),watched,w,h)
            # If an unrelated example is re-labelled, nothing crosses into
            # its neighbour. The binary cue above never enters the model.
            altered=y.clone()
            altered[0]=0
            a,b,c=attribution(model,x,altered,watched,w,h)
            assert torch.equal(a[1:],power[1:]) and not a[0] and not c[0].any()
            assert all(torch.equal(p,q) for p,q in zip(identical,model(x)))
            first,counts=ordinary(model,self.tape,ids)
            loss,metrics=teach(model,self.tape,ids)
            assert float(first.detach())==metrics["base"]
            assert abs(float(loss.detach())-metrics["base"]-SOURCE*metrics["credit"])<.00001
            assert all(counts[k]==metrics[k] for k in counts)
            derivative=torch.autograd.grad(power[:2].sum(),model.write.weight)[0]
            assert torch.isfinite(derivative).all() and derivative.abs().sum()>0

    def test_fit(self):
        for v in VARIANTS:
            net,opt=build(v,1)
            other,more=build(v,1)
            loc=torch.arange(len(self.course))
            first=raw_weights(net)
            for i in range(1,5):
                current=update(net,opt,self.tape,loc,i)
                assert current==update(other,more,self.tape,loc,i)
            assert raw_weights(net)!=first and raw_weights(other)==raw_weights(net)


if __name__=="__main__":
    unittest.main()
