"""CPU invariants and optional checks on a verified private language parent."""
import os
from pathlib import Path
import unittest
import numpy as np
import torch
from almanac_train import (new,order,STEPS,LOCK,verified,update,opt,labels,alphabet,setup,
                           observe,verify_parent,join)
from almanac_cases import audit,examples,sign,TASKS,VERBS,course
from almanac_cell import (steer,WIDTH,LIGHT,ARMS,output,buttons,start,step,sense,electrodes)
from almanac_world import Pad
from almanac_sense import array


class TestAlmanac(unittest.TestCase):
    def setUp(self):
        setup("cpu",1)

    def test_seal(self):
        assert sign(audit())==LOCK
        assert order(2).size()==(STEPS,64)
        trial=list(examples("familiar"))[1]
        assert trial["answers"][:4]==([0],[1],[0],[1,0,2])
        assert trial["answers"][4]==trial["answers"][5] and trial["permits"][4:]==(1,0)

    def test_axes(self):
        x=torch.arange(4*WIDTH).float().reshape(1,4,WIDTH)
        g=torch.eye(4).roll(1,0)[None]
        assert torch.equal(steer(x,g,"across"),x.roll(1,1))
        assert torch.equal(steer(x,g,"local"),x.roll(WIDTH//4,2))

    def test_no_time_travel(self):
        model=new(3)
        x=torch.randn(4,22,LIGHT)
        mask=torch.ones(4,22,dtype=torch.bool)
        h=model.receive(x[:,:11],mask[:,:11])
        twin=h.clone()
        y=model.receive(x[:,11:],mask[:,11:],h)
        assert torch.equal(h,twin)
        assert torch.allclose(y,model.receive(x,mask),atol=1.e-6,rtol=1.e-6)
        assert torch.equal(model.receive(x,mask&False,h),h)
        assert torch.max(torch.abs(y))<=1.

    def test_stop(self):
        end=torch.tensor([[1,-1,-1,-1,-1],[-1,-1,-1,-1,-1],[-1,1,-1,-1,1]])
        word=torch.zeros(3,4,4096)
        word[:,:,3070]=12.
        assert output((word,end,torch.ones(3),None)).tolist()==[
            [1,0,-1,-1,-1,-1],[1,5,3070,3070,3070,3070],[1,1,3070,-1,-1,-1]]

    @unittest.skipUnless(os.environ.get("CHECK_ALMANAC"),"requires a local private parent")
    def test_private(self):
        root=Path(os.environ["CIRCUIT_V2_HOME"])
        actor,bank,cfg,_=verified(root,os.environ["CHECK_ALMANAC"],1)
        items=list(course(2))[:8]
        ids=alphabet(actor)
        data,meta=observe(actor,bank,items,True)
        assert meta["restored"]==48 and meta["optical"]==56
        fake=[dict(d,after=1-d["after"],answers=None,actual=None,mention=None,permits=None) for d in items]
        other,_=observe(actor,bank,fake)
        assert all(torch.equal(a,b) for a,b in zip(data,other))
        goal=labels(ids,items)
        net=new(2)
        rail=electrodes(actor)
        g=torch.arange(48)
        for arm in ARMS:
            assert torch.equal(output(net(*join(data,g),rail,arm)),output(net(*join(other,g),rail,arm)))
        pad=Pad(bank,0,173)
        rgb=pad.show(items[0]["account"])
        assert set(buttons(actor,rgb)[0])==set(ids)
        stay=start(actor,rgb,[0,3,*ids[:3],-1])
        assert not step(actor,rgb,stay)[0].any()
        move=start(actor,rgb,[1,3,*ids[:3],-1])
        assert np.linalg.norm(step(actor,rgb,move)[0][:2])>0
        pad.cancel()
        assert not step(actor,pad.frame(),move)[0].any()
        verify_parent(actor,cfg)


if __name__=="__main__":
    unittest.main()
