"""A word region and a shared, changing electrical bank on the existing visual reader.

One input transition per fresh printed owner line. No answer dictionary, candidate
roster, word targets, scene objects, source strings or geometry in this step.
"""
from typing import NamedTuple
import re
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from doorway_cell import norm,last_voltage,line,THRESHOLD

SITES=18
KEYS=32
VAL=192
WIDTH=48
C=64
N=7
A=27
GAIN=12.
BIAS=3.
FEATURE=2*C+VAL
SETTLE=4


class Field(NamedTuple):
    ids:list
    ends:np.ndarray
    labels:np.ndarray


def locate_letters(view,port):
    # The fixed recogniser returns printable glyph electrodes. Only their
    # shapes and boundaries are used to group contiguous alphabetic current.
    ids=port.encode(view)
    spans=np.cumsum([len(port.output[t]) for t in ids])
    raw=bytes((view+32).astype(np.uint8))
    if b"".join(bytes((port.output[t]+32).astype(np.uint8)) for t in ids)!=raw:
        raise ValueError("unfaithful sensory alphabet")
    intervals=list(re.finditer(rb"[a-zA-Z]+",raw))
    if not intervals or len(intervals)>SITES:
        return None
    points=np.asarray([m.end() for m in intervals])
    last=np.searchsorted(spans,points)
    levels=np.zeros((len(intervals),VAL),np.float32)
    for j,m in enumerate(intervals):
        fragment=m.group()
        letters=[z-97 for z in fragment.lower()[:N-1]]
        letters.extend([26]*(N-len(letters)))
        levels[j,np.arange(N)*A+letters]=1.
        levels[j,-3:]=(int(65<=fragment[0]<=90),min(12,len(fragment))/12.,
                       float(m.end()<len(raw) and raw[m.end()] in b".?!"))
    return Field(ids,last,levels)


def sight(w,rgb,port):
    x=line(w,rgb,68)
    if x is None:
        return None
    return locate_letters(x,port)


def spectral(body,tokens,state):
    v,next_state=last_voltage(body,tokens,state)
    return torch.cat((norm(body.embedding(tokens))[...,:C],norm(v)[...,:C]),dim=-1),next_state


def grid(x,items):
    a=x.new_zeros(len(x),SITES,FEATURE)
    for j,f in enumerate(items):
        a[j,:len(f.ends),:C*2]=x[j,f.ends]
        a[j,:len(f.ends),C*2:]=torch.from_numpy(f.labels)
    return a


class LineState(NamedTuple):
    parent:tuple
    links:torch.Tensor


def readout(memory,query):
    charge=torch.bmm(query[:,None,:],memory).squeeze(1)
    return GAIN*charge[:,:N*A].reshape(-1,N,A)


def integrate(logits,labels,keep,competitive):
    # Separate positive and negative currents compete with retention.
    x=(logits-BIAS).masked_fill(~keep[:,:,None],-torch.inf)
    if competitive:
        combine=F.pad(x,(0,0,1,0)).softmax(1)
        prev=combine[:,0]
        mix=combine[:,1:]
    else:
        # Exact unrolling of b_next = (1-r) b + r y, independent local r.
        r=x.sigmoid()
        reverse=(1.-r).flip(1).cumprod(1).flip(1)
        prev=reverse[:,0]
        mix=r*F.pad(reverse[:,1:],(0,0,0,1),value=1.)
    return prev,torch.bmm(mix.transpose(1,2),labels),mix


class Proposal(NamedTuple):
    action:torch.Tensor
    query:torch.Tensor
    carry:torch.Tensor
    update:torch.Tensor
    mix:torch.Tensor


class Contacts(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in ("both","compete","local","separate"):
            raise ValueError(mode)
        self.local=mode in ("both","local")
        self.competitive=mode in ("both","compete")
        self.input=nn.Linear(FEATURE,WIDTH)
        self.wires=nn.Linear(WIDTH*3,WIDTH*2)
        self.connect=nn.Linear(WIDTH,KEYS)
        self.ask=nn.Linear(2*WIDTH,KEYS)
        self.act=nn.Linear(2*WIDTH,5)

    def initial(self,n):
        return self.input.weight.new_zeros(n,KEYS,VAL)

    def activity(self,levels,cycles=SETTLE):
        glyphs=levels[...,2*C:]
        visible=glyphs[...,0:A].sum(-1)>.5
        live=visible[...,None]
        start=self.input(levels)
        v=start.tanh()*live
        for _ in range(cycles):
            left=F.pad(v[:,:-1],(0,0,1,0)) if self.local else v
            right=F.pad(v[:,1:],(0,0,0,1)) if self.local else v
            z,g=self.wires(torch.cat((left,v,right),-1)).chunk(2,-1)
            v=(v+g.sigmoid()*((start+z).tanh()-v))*live
        size=live.sum(1).clamp_min(1)
        field=torch.cat((v.sum(1)/size,v.masked_fill(~live,-1.).amax(1)),dim=-1)
        logits=self.act(field)
        q=self.ask(field).softmax(-1)
        hold,change,share=integrate(self.connect(v),glyphs,visible,self.competitive)
        return Proposal(logits,q,hold,change,share)

    def forward(self,levels,bank,cycles=SETTLE):
        p=self.activity(levels,cycles)
        next_bank=p.carry.unsqueeze(-1)*bank+p.update
        return p.action,readout(next_bank,p.query),next_bank


def perceive(actor,contacts,image,state=None,cycles=SETTLE):
    band=sight(actor.w,image,actor.port)
    if band is None:
        return None
    ids=[1,*band.ids,3]
    if state is None:
        state=LineState(actor.net.initial(1),contacts.initial(1))
        ids.insert(0,0)
    value,parent=spectral(actor.net,torch.tensor([ids]),state.parent)
    blank=grid(value[:,-len(band.ids)-1:-1],[band])
    action,spelling,bank=contacts(blank,state.links,cycles)
    return action,spelling,LineState(parent,bank)


def intent(logits):
    best=logits.softmax(-1)
    confidence,chosen=best.max(-1)
    return torch.where(confidence>=THRESHOLD,chosen,2),chosen,confidence


def letters(answer):
    return answer.argmax(-1)


def finished(choices):
    end=choices==26
    finished_once=end.cumsum(1)>0
    return choices.masked_fill(finished_once,26),end.any(1)


def decode(sequence):
    out=[]
    for k in sequence:
        if k==26:
            break
        out.append(chr(97+int(k)))
    return "".join(out)
