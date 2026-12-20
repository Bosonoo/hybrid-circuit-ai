"""A destination readout on the same language stream as the visual keyboard.

The only observation for either transition is the current rendered RGB picture.
No operating-system, evaluator, prompt text, scene type, or target arrays here.
"""
from typing import NamedTuple
import numpy as np
import torch
from torch.nn import functional as F

from book_cell import norm
from typecase_cell import last_voltage
from daybook_cell import DeskWriter
from keyway_cell import align,colour,lattice,line,locate,symbols
from ribbon_cell import LiveSheet,observe,return_cap,RETURN

H=192
WIDTH=2*H
THRESHOLD=.65


def features(sequence,v,body,kind):
    """Activity averaged over visible letters plus activity at the last letter.

    The control uses the same two measurements at the input before recurrence.
    The end contact itself is outside both windows. Left and right padding are
    ignored here. The model consumes the symbols in normal order.
    """
    if kind=="input":
        v=body.embedding(sequence)
    else:
        assert kind=="live"
    x=norm(v)[...,:H]
    valid=sequence>=8
    last=(torch.arange(x.size(1),device=x.device)[None,:]*valid).max(1).values
    ends=x[torch.arange(len(sequence),device=x.device),last]
    mean=(x*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1.)
    return torch.cat((norm(mean),norm(ends)),1)


class Threshold(NamedTuple):
    page:LiveSheet
    levels:torch.Tensor
    choice:int
    closed:int


def header(rgb):
    tag=rgb[8,8]
    if np.array_equal(tag,[96,65,126]):
        return 0
    if np.array_equal(tag,[19,95,103]):
        return 1
    if np.array_equal(tag,[85,92,116]):
        return 2
    return -1


def doors(w,rgb):
    # The first letter on each badge and the gold corners are calibrated.
    # Count captions from their visible marks, without assumed positions.
    field=rgb[110:204]
    gold=(field[...,0]==217)&(field[...,1]==155)&(field[...,2]==45)
    y,x=np.where(gold[1:,1:]&~gold[:-1,1:]&~gold[1:,:-1])
    if len(x)!=3:
        return None
    x=x+1
    y=y+111
    if x.max()>665 or y.max()>178:
        return None
    patch=rgb[y[:,None,None]+np.arange(14,30)[None,:,None],x[:,None,None]+np.arange(10,18),1]
    labels=align(w,patch)
    return np.stack((x+67,y+22),-1).astype(np.float32),labels


class Front(DeskWriter):
    """A numeric hold of the selected port during the mouse reach."""
    def __init__(self,root,seed,motor,core,alphabet,contact,kind):
        super().__init__(root,seed,motor,core,alphabet)
        assert contact.shape==(3,WIDTH+1) and torch.isfinite(contact).all()
        self.contact=contact
        self.kind_read=kind

    def ready(self,previous=None):
        page=self.birth() if previous is None else previous
        return Threshold(page,torch.zeros(3),-1,0)

    def take(self,rgb,s):
        owner=line(self.w,rgb,68)
        if owner is None or not len(owner):
            return s._replace(closed=2)
        page=s.page
        codes=self.port.encode(owner)
        x=torch.tensor([[*(() if page.language else (0,)),1,*codes,3]])
        old=page.language if page.language else self.net.initial(1)
        v,state=last_voltage(self.net,x,old)
        f=features(x,v,self.net,self.kind_read)
        levels=F.linear(f,self.contact[:,:-1],self.contact[:,-1])[0].softmax(-1)
        choice=int(levels.argmax()) if float(levels.max())>=THRESHOLD else 2
        return Threshold(page._replace(language=state),levels,choice,int(choice==2))

    def move(self,rgb,s):
        zero=np.zeros(3,np.float32)
        # A changed page, dismissal or delayed transition never directs a click.
        if s.closed:
            return zero,s
        phase=header(rgb)
        if phase==1:
            return zero,s._replace(closed=5)
        if phase!=0:
            return zero,s._replace(closed=3)
        if s.choice<0:
            s=self.take(rgb,s)
        if s.closed:
            return zero,s
        point=locate(rgb)
        info=doors(self.w,rgb)
        if point is None or info is None:
            return zero,s._replace(closed=4)
        shape,labels=info
        desired=(ord("W")-32,ord("C")-32)[s.choice]
        which=np.flatnonzero(labels==desired)
        if len(which)!=1:
            return zero,s._replace(closed=4)
        pos,down=point
        action,page=self.emit(s.page,shape[which[0]],pos,down)
        return action,s._replace(page=page)

    def join(self,rgb,s):
        """Continue from the owner state exactly once after a visible launch."""
        if header(rgb)!=1 or colour(rgb)!=0 or s.closed!=5 or s.choice not in (0,1):
            return None
        label=align(self.w,rgb[14:30,30:38,1][None])[0]
        if label!=(ord("W")-32,ord("C")-32)[s.choice]:
            return None
        grid=lattice(rgb)
        enter=return_cap(rgb)
        row=observe(self.w,rgb)
        if grid is None or enter is None or row is None or row[0] or len(row[1]):
            return None
        keys=symbols(self.w,rgb,grid)
        if keys is None:
            return None
        page=s.page
        p=self.initial()._replace(place=np.vstack((grid,enter)),memory=page.memory.memory,
                                 keys=np.append(keys,np.int16(RETURN)),phase=1)
        val,history=self.net(torch.tensor([[2]]),page.language)
        return self.propose(page._replace(language=history,opening=False,memory=p,row=0),val[0,-1])
