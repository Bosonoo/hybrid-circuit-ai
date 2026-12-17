"""R3RETEACH. Opposed orders of the very same visual evidence.

No trainer. A tool is taught twice with the opposite outcome, once
in each order. A later query of a route depends on the latest lesson
in that context. Equal bags of observations cannot distinguish them.
"""
from pathlib import Path
import sys
from typing import NamedTuple
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from lex_world import Deck,Packet,make,ABC,plates,lexicon,message
from mep_world import HELD
from gesture_world import fingerprint

CODE="R3RETEACH"
STYLES=("short","busy","reverse","carrier","overflow")
N=128
SALTS=(317419,650179)
NOISE=32


class Case(NamedTuple):
    w:Deck
    late:torch.Tensor
    extras:Packet
    film:torch.Tensor
    tool:torch.Tensor

    def proof(self):
        return self.w.proof()+"."+fingerprint((self.late,*self.extras,self.film,self.tool))


def scene(salt,kind,n=N):
    assert n%4==0 and kind in STYLES
    w=make(salt,"reverse" if kind=="reverse" else "fresh",n)
    t=torch.arange(n)
    r=np.random.default_rng(78231+salt)
    g=n//4
    ix=t//4
    # Locate the target in the generator only. Within a group the two
    # conflicting demonstrations use the exact same tile, text and badge.
    pos=[]
    for u,k in enumerate((0,5)):
        f=w.films[:,k:k+2]
        mask=(f!=f[t^(1<<u)]).flatten(2).any(-1)
        assert mask.sum(-1).eq(1).all()
        pos.append(mask.long().argmax(-1)+k)
    late=torch.stack(pos,1)
    assert torch.equal(late,late[::4][ix])
    # Use a minimal-pair family of additional verbs. The tool, word,
    # raster and order are the same in all four histories.
    primary=w.events.tokens[::4,2,int(kind=="reverse")].tolist()
    secondary=w.swap.tokens[::4,0,int(kind=="reverse")].tolist()
    name=lambda a:"".join(ABC[i] for i in a if i)
    excluded=[{name(a),name(b)} for a,b in zip(primary,secondary,strict=True)]
    count=16 if kind=="overflow" else 4
    slots=count*2
    speech=[]
    # Each additional word appears in both tools, with an independent
    # release outcome. Repetition changes the film and the carrier.
    base_ids=np.arange(NOISE)%slots
    where=r.random((g,NOISE)).argsort(-1)
    k=base_ids[where]
    tools=k%2
    hold=r.integers(2,size=(g,slots))
    release=np.take_along_axis(hold,k,1).astype(bool)
    for i in range(g):
        choices=[v for v in lexicon(True) if v not in excluded[i]]
        terms=r.choice(choices,count,replace=False)
        lines=[]
        for j in range(NOISE):
            frame=HELD[r.integers(len(HELD))]
            if kind=="carrier":
                frame="Please {} this canvas."
            lines.append(frame.format(terms[k[i,j]//2]))
        speech.append(lines)
    stamp,_=plates(True)
    pairs=r.random((g,len(stamp))).argsort(-1)[:,:NOISE*2]
    a,b=stamp[pairs[:,::2]],stamp[pairs[:,1::2]]
    tools=torch.from_numpy(tools)
    tool=w.films[::4,:,0][torch.arange(g)[:,None],5*tools]
    lit=np.where(release[...,None],b,a)
    film=torch.from_numpy(np.stack((tool.numpy(),a,b,b,lit),2))[ix]
    empty=w.events.pixels[::4,0:1].expand(g,NOISE,*w.events.pixels.shape[2:])
    p=message(speech,empty)
    extras=Packet(*(x[ix] for x in p))
    if kind=="carrier":
        # One previously unheard common word in every example. Only
        # the verb varies within this identical, unlabelled frame.
        sent=[]
        for i,(a,b) in enumerate(zip(primary,secondary,strict=True)):
            sent.append(["Please {} this canvas.".format(name(a if q in late[4*i] else b))
                         for q in (0,1,5,6)])
        resp=message(sent,empty[:,:4])
        events=Packet(*(x.clone() for x in w.events))
        for dst,src in zip(events,resp,strict=True):
            dst[:,[0,1,5,6]]=src[ix]
        w=w._replace(events=events)
    return Case(w,late,extras,film,tools[ix])
