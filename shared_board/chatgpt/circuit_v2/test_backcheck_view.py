"""BACKCHECK. Null controls and direction of the gate are part of the test."""
from pathlib import Path
from typing import NamedTuple
import numpy as np
import torch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backcheck_view as run
from backcheck_run import opt


class Field(NamedTuple):
    language:tuple


def test():
    assert run.lock()==run.LOCK
    scores=torch.arange(4096,dtype=torch.float32)[None]/300.
    mask=torch.arange(4096)%5!=1
    x=torch.cat((torch.ones(1,2),opt.levels(scores,mask)),1)
    assert opt.lens(x,scores,mask,"soft")[0,-1]>x[0,-1]>opt.lens(x,scores,mask,"sharp")[0,-1]
    assert opt.lens(x,scores,mask,"soft")[0,2]<x[0,2]<opt.lens(x,scores,mask,"sharp")[0,2]
    bits=torch.arange(2300,dtype=torch.float64)*.01
    old=Field((0,(bits,)))
    other=Field((0,(-bits,)))
    z=np.ones(opt.rc.WIDTH)
    for mode in run.ARMS:
        w=opt.affect(old,other,mode,z).language[-1][0]
        assert w[opt.BANK][-1]==bits[opt.BANK][-1] and torch.equal(w[68:],bits[68:])
        assert torch.equal(w[:4],bits[:4])
        if mode in ("sham","natural","soft","sharp"):
            assert torch.equal(w,bits)
        if mode=="exchange":
            assert torch.equal(-w[4:68],bits[4:68])
        if mode in ("align","oppose"):
            assert np.isclose(opt.rc.signal(w[4:68].numpy(),z),1 if mode=="align" else -1)
        assert torch.equal(bits,torch.arange(2300,dtype=torch.float64)*.01)
    assert all(not u["sensitive"] for u in run.summarize({},{}))
    print("BACKCHECK unchanged logits, masks, pulse signs, write rates and absence passed")


if __name__=="__main__":
    test()
