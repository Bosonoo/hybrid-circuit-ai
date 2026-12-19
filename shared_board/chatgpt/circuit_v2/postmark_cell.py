"""A deliberately structured single transition for inspecting three-key delivery.

Only the observed image, weights and returned charge enter the actor. The
holding time, left-to-right verification, fixed grid and mismatch shutoff
are declared engineering priors. They do not demonstrate learned restraint.
"""
from typing import NamedTuple

import numpy as np
from postmark_optic import align,levels,read_bands,blank
from porthole_light import CENTRES,aperture,features,cursor
from porthole_cell import match,advance


class Trace(NamedTuple):
    bands: np.ndarray
    received: np.ndarray
    excess: np.ndarray
    field: np.ndarray
    illuminated: float
    motor: np.ndarray
    recovery: float
    last: float
    watch: np.ndarray
    ready: float
    contact: float


def zero(p):
    return Trace(np.zeros((2,24,64),np.uint8),np.stack([blank(),blank()]),np.array([False,False]),
                 np.zeros((4,2),np.float32),0.,np.zeros(p["out.weight"].shape[1],np.float32),
                 0.,0.,np.zeros(3,np.float32),0.,0.)


def choose(need,echo,excess):
    # Whole position code. Each valid prefix enables the next contact.
    same=need.argmax(1)==echo.argmax(1)
    present=echo[:,26]<.5
    mismatch=np.any(present&~same)
    done=np.cumprod(present*same)
    broken=not (present==done).all()
    veto=mismatch or broken or np.any(need[:,26]>.5) or np.any(excess)
    return done.astype(np.float32),float(not veto)


def locate(p,rgb,need):
    # First-view location trace. No alphabet-to-coordinate codes.
    _,keys=aperture(rgb)
    hunt=match(p,need[:,:26]@p["contact"],keys)
    pos=CENTRES[hunt.argmax(1)]
    # The coloured bar is a prior for the submit control, wherever lit.
    field=rgb[376:403]
    y,x=np.nonzero((field[:,:,0]==0)&(field[:,:,1]==105)&(field[:,:,2]==88))
    lit=float(len(x)>200)
    send=np.array([x.mean(),y.mean()+376] if len(x) else [0.,0.],np.float32)
    return np.concatenate([pos,send[None,:]],0),lit


def gate_time(prev,down,shown,timer):
    # Driven by visible red contact and a decaying current only. No pending
    # queue, accepted flag, missed click, or supplied deadline.
    recovery=1. if down else prev.recovery*.88
    watch=prev.watch
    if down:
        watch=shown.copy()
    if timer:
        if recovery<=.88**4.5<prev.recovery:
            watch=np.array([1.,*watch[:2]],np.float32)
        shown=watch
    else:
        if not np.array_equal(shown,watch):
            recovery=0.
    stop=.88**4.5 if timer else .88**17.5
    return shown,recovery,watch,bool(not down and recovery>stop)


class Hand:
    def __init__(self,p,kind,timer=False):
        self.p=p
        self.kind=kind
        self.timer=timer

    def initial(self):
        return zero(self.p)

    def tick(self,rgb,prev):
        bands=read_bands(rgb)
        if np.array_equal(bands,prev.bands):
            contacts,excess=prev.received,prev.excess
        else:
            contacts,excess=align(self.p,levels(bands))
        need,echo=contacts
        return self.drive(rgb,prev,bands,contacts,excess,need,echo)

    def drive(self,rgb,prev,bands,contacts,excess,need,echo):
        # Fixed placement through one trial. The first unobscured image
        # supplies a 2D trace. A shuffled or moving board after it can fail.
        if prev.ready:
            field,illum=prev.field,prev.illuminated
        else:
            field,illum=locate(self.p,rgb,need)
        pos,holding=cursor(rgb)
        shown,allow=choose(need,echo,excess)
        if self.timer:
            shown=prev.watch
            allow=float(not (np.any(need[:,26]>.5) or excess[0]))
        shown,recovery,watch,pause=gate_time(prev,holding==1.,shown,self.timer)
        select=int(shown.sum())
        signal=features(field[select]-pos,holding)
        proposal,motor=advance(self.p,self.kind,signal,prev.motor)
        gate=float(bool(allow and illum and holding>=0 and not pause))
        out=gate*proposal
        live=Trace(bands,contacts,excess,field,illum,motor,recovery,float(select),watch,1.,holding)
        return out,live,(int(not allow),int(pause),float(proposal[2]),float(gate))
