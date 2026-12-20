"""An explicit sensory trace for menu self-occlusion in DOORWAY."""
from typing import NamedTuple
import numpy as np
import torch
from doorway_cell import header,locate,doors
from ribbon_cell import LiveSheet

TOP,END=110,210
MAP_BYTES=(END-TOP)*800*4


class Trace(NamedTuple):
    page: LiveSheet
    levels: torch.Tensor
    choice: int
    closed: int
    field: np.ndarray


def sense(rgb,field,pos):
    """Remember only locations previously seen without the cursor.

    A code with last lane zero means never seen. An unknown location still
    appears occluded even when a neighbouring pixel has been seen before.
    """
    new=np.empty_like(field)
    new[...,:3]=rgb[TOP:END]
    new[...,3]=1
    x,y=map(int,pos)
    start,end=max(TOP,y-4),min(END,y+5)
    if start>=end:
        return rgb,new
    part=np.s_[start-TOP:end-TOP,x-4:x+5]
    was=field[part]
    new[part]=was
    view=rgb.copy()
    patch=view[start:end,x-4:x+5]
    np.copyto(patch,was[...,:3],where=was[...,3:]!=0)
    return view,new


class Shutter:
    def __init__(self,actor):
        self.actor=actor
        self.w=actor.w

    def ready(self,prior):
        return Trace(*self.actor.ready(prior),np.zeros((END-TOP,800,4),np.uint8))

    def move(self,rgb,s):
        zero=np.zeros(3,np.float32)
        if s.closed:
            return zero,s
        phase=header(rgb)
        if phase!=0:
            return zero,s._replace(closed=5 if phase==1 else 3)
        if s.choice<0:
            s=Trace(*self.actor.take(rgb,self.actor.ready(s.page)),s.field)
        if s.closed:
            return zero,s
        point=locate(rgb)
        if point is None:
            return zero,s._replace(closed=4)
        pos,down=point
        view,field=sense(rgb,s.field,pos)
        s=s._replace(field=field)
        info=doors(self.w,view)
        if info is None:
            return zero,s._replace(closed=4)
        shape,labels=info
        desired=(ord("W")-32,ord("C")-32)[s.choice]
        which=np.flatnonzero(labels==desired)
        if len(which)!=1:
            return zero,s._replace(closed=4)
        action,page=self.actor.emit(s.page,shape[which[0]],pos,down)
        return action,s._replace(page=page)

    def join(self,rgb,s):
        return self.actor.join(rgb,s)
