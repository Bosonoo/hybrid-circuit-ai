"""SUNDIAL. Structural checks, no fitting on evaluation data."""
import unittest
import numpy as np
import torch
from sundial_world import check,seal,course,samples,histories,SALT
from sundial_fit import new,settings,ARMS,LOCK,snapshot


class TestSundial(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_equivalence(self):
        assert seal()==LOCK
        records=[settings(k,1) for k in ARMS]
        assert len(set(z["initial"] for z in records))==1
        assert len(set(z["count"] for z in records))==1
        assert {z["states"] for z in records}=={32}

    def test_gold(self):
        for i in (1,2,3):
            z=course(i,17)
            for j,stream in enumerate(z.light.numpy()):
                selected=[]
                key=stream[0,1]
                last=-1
                for t,row in enumerate(stream):
                    if row[2]:
                        last=np.argmax(row[3:9])
                        if row[2]==key:
                            selected.append((last,z.clock[j,t]))
                    assert bool(z.valid[j,t])==(len(selected)>=2)
                    if len(selected)>=2:
                        v=selected[-2:][::-1]
                        assert [last]+[q for q,m in v]==z.goal[j,t].tolist()
                        assert [z.clock[j,t]-m for q,m in v]==z.time[j,t].tolist()

    def test_prefix(self):
        z=course(1,2)
        for name in ARMS:
            with torch.no_grad():
                m=new(name,3)
                pred,state=m(z.light[:4])
                x=z.light[:4].clone()
                x[:,14:,1:].neg_()
                assert torch.equal(m(x)[0][:,:14],pred[:,:14])
                _,s=m(x[:,:14])
                assert torch.equal(m(x[:,14:],s)[0],m(x[:,14:],snapshot(s))[0])
                assert float(state.abs().max())<=2.**.5

    def test_clock(self):
        x=course(2,6).light
        for a,b in (("gru","elapsed"),("real","orbit"),("real","event")):
            q=new(a,2)(x[:3])[0].detach()
            r=new(b,2)(x[:3])[0].detach()
            if a=="gru":
                assert torch.allclose(q,r,atol=1.e-6)
            else:
                assert not torch.allclose(q,r)


if __name__=="__main__":
    unittest.main()
