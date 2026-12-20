"""A shared exposure and lexical voltage bank. No simulator or answer metadata."""
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from keyway_cell import align,colour,lattice,line,symbols,Pen
from keywayr_cell import Surface
from parcel_route import Routed
from parcel_cell import State
from postmark_mount import load


def lights(rgb):
    # Uniform 4 by 4 pooling. This motion detector spans most of the image.
    return rgb[96:280,32:768,1].reshape(46,4,184,4).sum((1,3),dtype=np.uint16)


def blocks(pixels):
    x=(255.-pixels.astype(np.float32))/213.
    return x.reshape(-1,24,2,24,2).mean((2,4)).reshape(-1,576)


def patches(rgb):
    xs=120+140*np.arange(5)
    return blocks(np.stack([rgb[204:252,x-24:x+24,1] for x in xs]))


def tags(lens,rgb):
    # Five fixed visual stations, three monospaced glyphs per name.
    cells=np.stack([rgb[331:347,x-12:x+12,1] for x in 120+140*np.arange(5)])
    ids=align(lens,cells.reshape(5,16,3,8).transpose(0,2,1,3).reshape(15,16,8))-65
    return ids.reshape(5,3)


def letters(ids):
    # No word list or syntax. Pack a lowercased printed line into the
    # 14 by 10 spelling currents of the predecessor, including punctuation.
    if ids is None:
        return None
    x=np.zeros((14,10),np.uint8)
    i=k=0
    for q in ids:
        q=int(q)
        if q==0 or q in (14,31,12):
            if k:
                i+=1
                k=0
            if q:
                if i>=14:
                    return None
                x[i,0]={14:27,31:28,12:29}[q]
                i+=1
            continue
        if 33<=q<=58:
            q+=32
        if i>=14 or k>=10 or not 65<=q<=90:
            return None
        x[i,k]=q-64
        k+=1
    return x


class Light(nn.Module):
    def __init__(self):
        super().__init__()
        self.field=nn.Linear(576,64)
        self.key=nn.Linear(64,9)
        self.timing=nn.Linear(2,8,bias=False)

    def write(self,image,names,charge,bank):
        z=F.silu(self.field(image))
        raw=self.key(z)
        icon=F.normalize(F.softplus(raw[:,:,:8]),dim=2,eps=1.e-6)
        time=F.normalize(F.softplus(self.timing(torch.cat([1-charge,charge],dim=-1))),
                         dim=-1,eps=1.e-6)
        keys=(icon[:,:,:,None]*time[:,None,None,:]).flatten(-2)
        # Completely white patches cannot write. No shape threshold, person
        # lookup or hand-selected key. Five proposals see the same pre-bank.
        active=(image.amax(-1,keepdim=True)>0.).float()
        gain=.99*torch.sigmoid(raw[:,:,8:])*active
        keys=keys*active
        vals=F.one_hot(names.long(),32).float().flatten(-2)
        read=torch.bmm(keys,bank)
        # Bound gain by the largest row sum of the Gram matrix.
        gram=torch.bmm(keys,keys.transpose(1,2))
        scale=gram.sum(2).amax(1).clamp_min(1.)[:,None,None]
        change=torch.bmm(keys.transpose(1,2),gain*(vals-read))/scale
        return bank+change,keys,gain


class Slate(nn.Module):
    def __init__(self,root,form,seed,clock):
        super().__init__()
        self.clock=clock
        self.core=Routed(form)
        coeffs,record=load(Path(root)/("v2holdmemory"+form.lower()+str(seed)),"bank")
        assert record["form"]==form and record["seed"]==seed and record["changed"]==0
        self.core.load_state_dict({k:torch.from_numpy(v) for k,v in coeffs.items()},strict=True)
        self.core.requires_grad_(False)
        self.proof=record["weights"]
        self.eye=Light()

    def exposure(self,image,names,history,q):
        charge=q if self.clock else torch.zeros_like(q)
        bank,k,g=self.eye.write(image,names,charge,history.bank)
        # One charge changes only on a new accepted panel. An absent
        # exposure, a repeated frame or silence cannot change the bank.
        return State(history.slow,bank,history.commits+1.),q+(1.-q)*.95,k,g

    def forward(self,images,names,question):
        s=self.core.start(len(images))
        q=s.commits
        for img in images.unbind(1):
            s,q,_,_=self.exposure(img,names,s,q)
        return self.core.advance(question[:,None],s)[1]


class View(NamedTuple):
    role:State
    time:torch.Tensor
    prior:np.ndarray
    seen:np.ndarray
    steady:int
    hand:Pen
    fault:int


def empty():
    return np.empty(0,dtype=np.uint16)


class Observer(Surface):
    """One RGB observation. Horizontal, vertical and pressure proposals."""
    def __init__(self,root,form,seed,clock,core):
        super().__init__(root,"rc" if form=="PD4" else "gru",seed,False,48)
        self.core=core
        assert self.core.clock==clock and self.core.core.form==form

    def birth(self):
        r=self.core.core.start(1)
        return View(r,r.commits.clone(),empty(),empty(),0,self.initial(),0)

    def observe(self,rgb,s):
        patch=lights(rgb)
        n=min(3,s.steady+1) if np.array_equal(s.prior,patch) else 1
        s=s._replace(prior=patch,steady=n)
        if n<3 or np.array_equal(patch,s.seen):
            return s
        names=tags(self.w,rgb)
        if names.min()<0 or names.max()>=26:
            return s._replace(fault=2)
        image=torch.from_numpy(patches(rgb)[None])
        values=torch.from_numpy(names[None])
        r,t,_,_=self.core.exposure(image,values,s.role,s.time)
        return s._replace(role=r,time=t,seen=patch)

    def query(self,rgb,s):
        unit=letters(line(self.w,rgb,68))
        loc=lattice(rgb)
        if unit is None or loc is None:
            return s._replace(fault=3)
        keys=symbols(self.w,rgb,loc)
        if keys is None:
            return s._replace(fault=4)
        x=torch.from_numpy(unit[None,None])
        field,y=self.core.core.advance(x,s.role)
        code=y[0].argmax(-1).numpy().astype(np.int16)+65
        pen=s.hand._replace(phase=1,keys=keys,place=loc,expected=code)
        return s._replace(role=field,hand=pen,prior=empty(),seen=empty(),steady=0)

    @torch.inference_mode()
    def act(self,rgb,s):
        assert rgb.shape==(450,800,3) and rgb.dtype==np.uint8
        off=np.zeros(3,np.float32)
        if s.fault:
            return off,s
        if not s.hand.phase:
            if np.array_equal(rgb[82,120],[21,98,101]):
                return off,self.observe(rgb,s)
            if colour(rgb)<0:
                if s.prior.size or s.seen.size:
                    s=s._replace(prior=empty(),seen=empty(),steady=0)
                return off,s
            s=self.query(rgb,s)
            if s.fault:
                return off,s
        raw,pen=super().tick(rgb,s.hand)
        return raw,s._replace(hand=pen)
