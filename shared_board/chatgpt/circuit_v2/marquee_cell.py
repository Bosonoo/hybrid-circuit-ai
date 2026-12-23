"""MARQUEE. The policy input is RGB and frame age. One shared writer.

The grid, segmentation convention and vocabulary are supplied. The code
knows no face, case, task, prompt, expected length, answer or desired action.
"""
import numpy as np
import torch
from typing import NamedTuple
import foldoutr_cell as eye
from towline_cases import clauses
from knotwork_cases import SLOTS,expose


class Turn(NamedTuple):
    pieces:list
    contacts:np.ndarray
    lag:np.ndarray


def equal(a,b):
    if a is None or b is None:return a is b
    return a.pieces==b.pieces and np.array_equal(a.contacts,b.contacts) and np.array_equal(a.lag,b.lag)


class Sensors:
    def __init__(self,old,book,tokenizer):
        self.old=old
        self.bank={w:j for j,w in enumerate(book)}
        self.tokenizer=tokenizer
        assert old.shape==(129,190) and len(self.bank)==131

    def encode(self,line):
        if not line or len(clauses(line))>SLOTS:return None
        ids=[x+8 for x in self.tokenizer.encode(line).ids]
        if not ids or min(ids)<8 or max(ids)>=4096:return None
        x,r=expose([line],self.bank)
        assert x.shape==(1,SLOTS,131) and r.shape==(1,131)
        return Turn([0,1,*ids,3,2],x[0],r[0])

    def see(self,rgb,age,contact):
        if age!=0:return None
        content=eye.observe(self.old,rgb,contact)
        return None if content is None else self.encode(content)


class Activity(NamedTuple):
    author:torch.Tensor
    output:torch.Tensor
    detected:torch.Tensor
    evidence:torch.Tensor
    onset:torch.Tensor
    alive:torch.Tensor
    pending:torch.Tensor


def begin(clock,read,items):
    n=clock.x.size(0)
    assert len(items)==n
    empty=Turn([0],np.zeros((SLOTS,131),np.float32),np.zeros(131,np.float32))
    filled=[x if x is not None else empty for x in items]
    onset=torch.tensor([x is not None for x in items])
    word,index=read.gather(torch.from_numpy(np.stack([x.contacts for x in filled])),
                           torch.from_numpy(np.stack([x.lag for x in filled])))
    raw,state=clock.advance([x.pieces for x in filled])
    return Activity(state,raw,word,index,onset,onset.clone(),read.initial(n))


def propose(read,s,mask):
    z,gate,active=read.currents(s.output,s.detected,s.evidence,s.onset,s.pending)
    assert torch.isfinite(z).all()
    plain=z.argmax(-1)
    chosen=z.masked_fill(~mask,-torch.inf).argmax(-1)
    assert mask[chosen].all()
    return torch.where(s.alive,chosen,-1),active,s.alive&~mask[plain],gate


def advance(clock,read,s,sent,active):
    # No feedback of held-out labels. Advance only on the piece actually issued.
    live=s.alive
    valid=sent.ge(0)&live
    received=sent.clamp_min(0)
    pending=torch.where(valid[:,None,None,None],read.commit(received,active),s.pending)
    clock.buf.copy_(s.author)
    clock.x[:,0].copy_(received)
    data=clock.one()
    state=torch.where(valid[:,None],data[:,4096:],s.author)
    raw=torch.where(valid[:,None],data[:,:4096],s.output)
    clock.ticks+=1
    return Activity(state,raw,s.detected,s.evidence,s.onset&~valid,live&sent.ne(3),pending)


def respond(clock,read,items,mask):
    s=begin(clock,read,items)
    origin=s
    tape=[]
    bad=torch.zeros(len(items),dtype=torch.long)
    for _ in range(192):
        if not s.alive.any():break
        sent,active,blocked,_=propose(read,s,mask)
        tape.append(sent)
        bad+=blocked.long()
        s=advance(clock,read,s,sent,active)
    outputs=[[] for _ in items]
    if tape:outputs=[[k for k in seq if k!=-1]for seq in torch.stack(tape,1).tolist()]
    return outputs,bad.tolist(),origin,s
