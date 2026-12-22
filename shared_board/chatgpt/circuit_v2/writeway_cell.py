"""WRITEWAY. A single extra current from the writer's request state to its existing menu."""
from pathlib import Path
import math
import sys
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from longview_cell import WIDTH
from inkwell_cell import GAIN,THRESHOLD,words

RANK=32
SIZE=(WIDTH+1)*RANK+(RANK+1)*3


class Ordered(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce=nn.Linear(WIDTH,RANK)
        self.returning=nn.Linear(RANK,3)
        nn.init.zeros_(self.returning.weight)
        nn.init.zeros_(self.returning.bias)
        assert sum(p.numel() for p in self.parameters())==SIZE==4227

    def forward(self,z):
        assert z.ndim==2 and z.shape[-1]==WIDTH
        return self.returning(self.reduce(z).tanh())

    def current(self,body):
        # This is the actual post-owner goal. The writer has already advanced.
        # Never feed the same message through the full circuit a second time.
        return self(body[-2][0])


def old(ids,pins):
    return GAIN*(words(ids) @ pins)


def pick(logits):
    p=logits.softmax(-1)
    assert torch.isfinite(p).all()
    return torch.where(p.max(-1).values>=THRESHOLD,p.argmax(-1),2)


def route(ids,pins,body,addition=None):
    logits=old(ids,pins)
    if addition is not None:
        logits=logits+addition.current(body).squeeze(0).to(logits)
    return logits.softmax(-1)


def fast_request(net,ids,previous):
    # Factor only the update already inside SCRIPTORIUM. Use training and
    # independent proposal measurements only. No carried copy in the hand.
    assert ids.ndim==2 and ids.shape[0]==len(previous[0])
    light=net.embedding(ids)*math.sqrt(net.d)
    _,goal=net.goal(light,ids,previous)
    return goal


def signals(net,rows,prior=None,chunk=32):
    # Exact-length buckets so shorter histories never see artificial symbols.
    n=len(rows)
    assert n and all(rows)
    out=net.embedding.weight.new_empty((n,WIDTH))
    groups={}
    for j,row in enumerate(rows):
        groups.setdefault(len(row),[]).append(j)
    for indices in groups.values():
        for start in range(0,len(indices),chunk):
            ref=indices[start:start+chunk]
            tokens=torch.tensor([[1,*rows[j],3,2] for j in ref],dtype=torch.long)
            init=(net.goal.initial(len(ref)) if prior is None else
                      tuple(a[ref].contiguous() for a in prior))
            out[ref]=fast_request(net,tokens,init)[0]
    assert torch.isfinite(out).all()
    return out
