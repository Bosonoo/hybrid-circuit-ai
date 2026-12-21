"""ABSENCE. Current equivalence, earlier behaviour, gradients and negative control."""
from pathlib import Path
import os
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from absence_fit import (cases,MODELS,init,COUNT,END,UPDATE,order,frozen,response,learn,fitting,lessons,
                   verify,identical,slice_posts,ADAPTED,EPS,raw_weights)
from absence_cases import PRINTED
from notepad_course import assemble_model

ROOT=Path(os.environ["CIRCUIT_V2_HOME"])


class Tests(unittest.TestCase):
    def test_schedule(self):
        deck,group,lock=cases()
        assert len(deck)==24 and lock["in_old_prompt"]==1
        assert len({e["read"] for e in deck})==24 and all(x["other"]!="unknown" for x in deck)
        assert {x["other"] for x in deck if x["topic"]}==set(PRINTED)
        assert len(group)==COUNT and END==1024
        for i in (1,2,3):
            seq=order(i).flatten()
            assert len(seq)==24*END and (seq.bincount()==64).all()
        assert ADAPTED==289

    def test_held(self):
        actor,bank,_=assemble_model(ROOT,MODELS[1],1)
        base=actor.net.region.requires_grad_(False)
        _,practice,_=cases()
        idx=list(range(12))+list(range(17,26))+list(range(48,54))+list(range(66,74))
        data,_=lessons(actor,bank,[practice[i] for i in idx])
        cache,drift=frozen(base,data)
        assert drift<=EPS
        assert cache.empty.sum()==12
        pos=torch.arange(24)
        a,b=init(base,1)
        c,d=init(base,1)
        assert raw_weights(a)==raw_weights(c)
        # Switching only the label cannot alter the forward activations.
        x=slice_posts(cache,pos)
        y=x._replace(empty=~x.empty)
        with torch.no_grad():
            actual,aux=response(a,x)
            wrong,skew=response(a,y)
            assert torch.equal(actual,wrong) and torch.equal(aux,skew)
            assert torch.equal(fitting(a,x,"plain")[0],fitting(a,y,"plain")[0])
            assert not torch.equal(fitting(a,x,"label")[0],fitting(a,y,"label")[0])
        for j in range(1,5):
            m=learn(a,b,cache,"plain",pos,j)
            n=learn(c,d,cache,"label",pos,j)
            assert n["empty"] and n["ink"] and n["memory"]
            assert n["null_gradient"]>0 and n["contact_gradient"]>0
        assert raw_weights(a)!=raw_weights(c)
        for net in (a,c):
            identical(base,net)
            assert verify(net,data,cache)<=EPS


if __name__=="__main__":
    unittest.main()
