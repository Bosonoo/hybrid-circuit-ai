"""R3PONDER. Ambiguity, requests for a clue and corrected conclusions.

Exercise construction is kept separate from electrical measurements. All
messages are raw R3XR strings and all pictures are the existing RGB scenes.
"""
from pathlib import Path
import sys
import torch
import numpy as np
from torch.nn import functional as F
from functools import lru_cache
from typing import NamedTuple

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from overlap_world import (Dialogue,TEXT,Packet,unique,Cards,sample,fingerprint)
from switch_exam import NEW
from gesture_world import segments,pools

CODE="R3PONDER"
EVENTS=("fork","left","right","redirect0","redirect1","single","void")
TICKS=9
DIMS=16
SALTS=(368083,901211)
DECKS=("near","deep","stagger","phrasing")
TEST=128
FIT=1024
GAP=8


def raster(value):
    seg=segments("cpu")
    return seg[torch.arange(5),value[...,:-1],value[...,1:]].amax(-3)


@lru_cache(maxsize=1)
def optics():
    # Use unlabelled practice strokes alone, with no held outcomes.
    candidates=pools("cpu",False)[0]
    r=np.random.default_rng(679901)
    examples=candidates[r.choice(len(candidates),size=1024,replace=False)]
    x=raster(examples).reshape(len(examples),-1).double().numpy()
    mean=x.mean(0)
    _,_,v=np.linalg.svd(x-mean,full_matrices=False)
    axes=v[:DIMS].copy()
    axes*=np.sign(axes[np.arange(DIMS),np.abs(axes).argmax(1)])[:,None]
    return torch.tensor(mean,dtype=torch.float32),torch.tensor(axes.T.copy(),dtype=torch.float32)


def images(glyphs):
    # In the simulator touching a visible picture stamps it alone on
    # a blank page. The fourth outcome leaves that page blank.
    visible=raster(glyphs).flatten(-2)
    outcome=F.pad(visible,(0,0,0,1))
    mean,axes=optics()
    return F.normalize((outcome-mean) @ axes,dim=-1)


class Problems(NamedTuple):
    intro:Packet
    triggers:Packet
    key:torch.Tensor       # [b,event,2] true endpoint(s), only for scoring
    draw:torch.Tensor      # [b,3,6] stroke by screen position
    spelling:torch.Tensor  # [b,3,3] name by screen position
    future:torch.Tensor    # [b,4,16] actual candidate image effects
    coin:torch.Tensor      # [b] sample one later truth for fitting the forecast
    delay:torch.Tensor     # [b,3] actual path lengths for analysis, never inputs

    def take(self,a,b):
        frame=lambda z:Packet(*(v[a:b] for v in z))
        return Problems(frame(self.intro),frame(self.triggers),*(q[a:b] for q in self[2:]))

    def proof(self):
        return fingerprint((*self.intro,*self.triggers,*self[2:]))


def graph(r,book,names,depths):
    # Each source branches to two different end pictures. The other
    # source shares exactly one endpoint. Tails have one to four links.
    n=len(names)
    row=np.arange(n)
    objects=names[:,:3]
    order=r.random((n,3)).argsort(1)
    show=book.code(r,"show",objects[row[:,None],order])
    tail=[]
    for k in range(max(1,int(depths.max())-1)):
        left=names[:,6+3*k:9+3*k]
        right=objects if k==0 else names[:,3+3*k:6+3*k]
        tail.append(book.route(r,left,right,False))
    # Every possible direction gets the same tail length within a
    # world in ordinary practice. The held stagger varies by destination.
    start=np.where(depths==1,0,6+3*(depths-2))+np.arange(3)
    access=names[row[:,None],start]
    flip=r.integers(2,size=(n,3))
    a=(np.arange(3)+1+flip)%3
    b=(np.arange(3)+2-flip)%3
    trunk=names[:,3:6]
    first=book.route(r,trunk,access[row[:,None],a],False)
    second=book.route(r,trunk,access[row[:,None],b],True)
    edges=np.concatenate([first,second,*tail],1)
    rank=r.random(edges.shape)
    rank[:,:6]=np.concatenate((np.minimum(rank[:,:3],rank[:,3:6]),
                                np.maximum(rank[:,:3],rank[:,3:6])),1)
    return np.concatenate((show,edges[row[:,None],rank.argsort(1)]),1),order,access


def make(seed,kind,n=TEST):
    assert kind in ("practice",*DECKS)
    held=kind!="practice"
    # Same raw worlds across the deep and phrasing conditions. Separate
    # random streams avoid accidental differences due to template counts.
    book=Dialogue("cpu",held,NEW if kind=="phrasing" else TEXT)
    r=np.random.default_rng(seed+873461)
    names=sample(r,n,16,book.n)
    cards=Cards("cpu",seed+732373,held)
    values=cards.world.motifs[unique(r,len(cards.world.motifs),n)]
    order=r.random((n,3)).argsort(1)
    first,one,two=order.T
    direct=r.integers(3,size=n)
    coin=torch.from_numpy(r.integers(2,size=n))
    depth=1 if kind=="near" else 4
    delay=np.full((n,3),depth,dtype=int)
    if kind=="practice":
        delay[:]=r.integers(1,3,size=(n,1))
    if kind=="stagger":
        delay=np.array([1,2,4])[r.random((n,3)).argsort(1)]
    raw,targets,access=graph(np.random.default_rng(seed+50513),book,names,delay)
    ix=np.arange(n)
    origin=book.code(r,"begin",names[ix,3+first])
    # Same message except for one name. Save the RNG state too so there
    # is no wording cue for the hidden side.
    state=r.bit_generator.state
    left=book.code(r,"join",names[ix,3+two])
    r.bit_generator.state=state
    right=book.code(r,"join",names[ix,3+one])
    assert (book.letters[left]!=book.letters[right]).any(-1).sum(-1).eq(1).all()
    alter0=book.code(r,"change",access[ix,two])
    alter1=book.code(r,"change",access[ix,one])
    single=book.code(r,"single",access[ix,direct])
    missing=book.code(r,"single",names[:,15])
    cues=np.stack((origin,left,right,alter0,alter1,single,missing),1)
    marks=torch.full((n,raw.shape[1]+1),-1,dtype=torch.long)
    marks[:,:3]=torch.from_numpy(targets)
    frames,where=cards.draw(values,marks)
    pos=where[:,-1]
    by_place=pos.argsort(1)
    draw=values[ix[:,None],by_place]
    spelling=book.spelling[names[:,:3]][ix[:,None],by_place]
    def packet(msg,view):
        return Packet(book.end[msg],book.letters[msg],view)
    intro=packet(raw,frames[:,:-1])
    triggers=packet(cues,frames[:,-1:].expand(-1,len(EVENTS),-1,-1,-1))
    final=pos[ix[:,None],np.stack((one,one,two,two,one,direct,direct),1)]
    final[:,-1]=3
    key=final[...,None].expand(-1,-1,2).clone()
    key[:,0,1]=final[:,2]
    assert key[:,0,0].ne(key[:,0,1]).all()
    assert torch.equal(key[:,1],key[:,4]) and torch.equal(key[:,2],key[:,3])
    return Problems(intro,triggers,key,draw,spelling,images(draw),coin,torch.from_numpy(delay))
