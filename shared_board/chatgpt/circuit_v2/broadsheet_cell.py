"""A continuous reader and typist using the single BOOKSTAND policy.

This file never sees the simulator, history index, reference answer or
hidden timing. A marked posted line is an edge. A blank tick keeps the
writer state and advances the device clock without emitting a character.
"""
from typing import NamedTuple
import torch
import numpy as np
from linotype_cell import Live,ink,colour,quiet
from foldout_cell import strip
from foldoutr_cell import read,normal,currents

IDLE=np.zeros(3,np.float32)


class Continuous(NamedTuple):
    working:Live
    elapsed:int
    previous:int
    arrivals:int
    understood:int
    cuts:int
    declines:int


def marker(rgb):
    return bool((rgb[91,[61,708]]==(43,125,179)).all()and (rgb[5,[16,700]]==(96,65,126)).all())


def initial(policy,pair):
    return Continuous(policy.birth(pair),0,0,0,0,0,0)


def receive(policy,x,pair,during):
    if not during:return policy.sensor.see(x,0,pair)
    length=strip(x,68,64)
    if not length:return None
    light=x[68:84,80:80+8*length,1].reshape(16,length,8).transpose(1,0,2)
    features=normal(255-light)
    decoded=read(currents(policy.sensor.old,features),features,pair)
    return policy.sensor.encode(decoded)


def charge(clock,prior,ids):
    # The source's One.advance always begins a new visit. Within this
    # visit begin with the same previous state and never inject zero.
    assert ids and min(ids)>=1 and max(ids)<4096
    clock.buf.copy_(prior)
    for piece in ids:
        clock.x.fill_(piece)
        data=clock.one()
        clock.buf.copy_(data[:,4096:])
        clock.ticks+=1
    return data[:,:4096].clone(),clock.buf.clone()


def begin(policy,old,item):
    if old is None:return ink.begin(policy.clock,policy.readout,[item])
    assert item.pieces[0]==0
    raw,history=charge(policy.clock,old.author,item.pieces[1:])
    x=torch.from_numpy(item.contacts[None])
    r=torch.from_numpy(item.lag[None])
    features,memory=policy.readout.gather(x,r)
    active=torch.ones(1,dtype=torch.bool)
    return ink.Activity(history,raw,features,memory,active.clone(),active,policy.readout.initial(1))


def on_post(policy,w,item):
    pen=policy.hand.initial()._replace(memory=w.pen.memory,phase=1)
    speech=begin(policy,w.speech,item)
    empty=Live(w.impression,speech,pen,-1,0,0,0,0,0,0)
    return policy.preview(empty)


def during_contact(policy,w,item):
    # Do not feed an unconfirmed outgoing piece to the author. Hold its
    # pending logits while hearing the notification. A permitted continuation
    # commits the piece only later, on the actual visible echo.
    assert item.pieces[0]==0 and item.pieces[-1]==2
    _,state=charge(policy.clock,w.speech.author,item.pieces[1:-1])
    voice=w.speech._replace(author=state)
    declined=int(item.lag[-3]>.5)
    return w._replace(speech=voice,finished=declined),declined


@torch.no_grad()
def tick(policy,rgb,s,age=0):
    w=s.working
    s=s._replace(elapsed=s.elapsed+1)
    if age or rgb.shape!=(450,800,3)or rgb.dtype!=np.uint8:
        a,w=quiet(w,41)
        return a,s._replace(working=w),None
    current=int(marker(rgb))
    edge=current and not s.previous
    s=s._replace(previous=current)
    item=None
    live=colour(rgb)
    if edge:
        during=live==1
        item=receive(policy,rgb,w.impression,during)
        s=s._replace(arrivals=s.arrivals+1,understood=s.understood+int(item is not None),
                     cuts=s.cuts+int(during))
        if item is None or live<0 or (during and w.speech is None):
            a,w=quiet(w,42)
            return a,s._replace(working=w),item
        if during:
            w,declined=during_contact(policy,w,item)
            s=s._replace(declines=s.declines+declined)
        else:w=on_post(policy,w,item)
    if live<0:
        # The marker and the focus rim disappeared. Hold every committed
        # language value and the learned hand memory until a real post.
        a,w=quiet(w,w.issue)
    elif w.speech is None:
        a,w=IDLE,w
    else:a,w=policy.tick(rgb,w,age)
    return a,s._replace(working=w),item
