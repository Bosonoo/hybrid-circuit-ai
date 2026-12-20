"""One FERRY state step. Incoming light only, outgoing relative motion and pressure."""
from typing import NamedTuple
import numpy as np
import torch
from keyway_cell import align,locate,lattice,symbols
from keywayr_cell import Surface
from dovetail_cell import perceive,intent,finished

HOLD=8
PRINT=np.asarray([[ord(c)-32 for c in s.ljust(6)] for s in ("Write","Chat")],np.int16)


class Action(NamedTuple):
    words:object
    pen:tuple
    kind:int
    levels:np.ndarray
    contact:np.ndarray
    goal:np.ndarray
    age:int
    code:int


def start(actor):
    return Action(None,actor.initial(),2,np.zeros(5,np.float32),np.full(7,26,np.int16),
                  np.full(2,-1,np.float32),0,0)


def spelling(charges):
    stop=np.flatnonzero(charges==26)
    if not len(stop) or stop[0]==0:
        return None
    return (charges[:int(stop[0])]+65).astype(np.int16)


def heading(eye,image):
    # Locate the five gold edges in the calibrated narrow strip. Read exactly
    # six columns per label. Empty columns give spaces in the trained alphabet.
    row=image[103]
    gold=(row[:,0]==217)&(row[:,1]==155)&(row[:,2]==45)
    edge=np.flatnonzero(gold&~np.roll(gold,1))
    if len(edge)!=5 or edge[0]<1 or edge[-1]+99>=800:
        return None
    samples=image[106:122,edge[:,None]+np.arange(6,54),1]
    patches=samples.transpose(1,0,2).reshape(5,16,6,8).transpose(0,2,1,3).reshape(-1,16,8)
    caption=align(eye,patches).reshape(5,6)
    targets=np.stack((edge+99,np.full(5,114)),1).astype(np.float32)
    return caption,targets


def opening(actor,region,image,old):
    found=perceive(actor,region,image,old.words)
    if found is None:
        return old._replace(code=1)
    a,b,state=found
    issued,_,_=intent(a)
    out,_=finished(b.argmax(-1))
    kind=int(issued[0])
    request=out[0].numpy().astype(np.int16)
    next_state=old._replace(words=state,kind=kind,contact=request,code=0,
                  levels=a.softmax(-1)[0].numpy().copy(),age=0)
    if kind>=3:
        text=spelling(request)
        if text is None:
            return next_state._replace(code=2)
        if kind==3:
            loc=lattice(image)
            if loc is None:
                return next_state._replace(code=3)
            board=symbols(actor.w,image,loc)
            if board is None:
                return next_state._replace(code=4)
            blank=actor.initial()._replace(memory=old.pen.memory,expected=text,phase=1,
                                            keys=board,place=loc)
            next_state=next_state._replace(pen=blank)
    return next_state


def match(labels,kind,charges):
    if kind in (0,1):
        want=PRINT[kind]
    else:
        assert kind==4
        word=spelling(charges)
        if word is None:
            return None
        want=np.zeros(6,np.int16)
        want[:len(word)]=word
    ids=np.flatnonzero((labels==want).all(1))
    return int(ids[0]) if len(ids)==1 else None


def move(actor,region,image,st):
    assert image.shape==(450,800,3) and image.dtype==np.uint8
    zero=np.zeros(3,np.float32)
    if np.array_equal(image[13,13],[184,117,43]):
        return zero,opening(actor,region,image,st),zero
    if st.code or st.kind==2:
        return zero,st,zero
    header=image[8,8]
    if not np.array_equal(header,[18,34,55]):
        return zero,st._replace(code=6 if np.array_equal(header,[10,117,86]) else 7),zero
    if st.kind==3:
        motion,new=Surface.tick(actor,image,st.pen)
        return motion,st._replace(pen=new,code=10+new.reject if new.reject else 0),motion
    view=locate(image)
    if view is None:
        return zero,st._replace(code=5),zero
    pos,down=view
    masked=False
    # Recheck all labels at every decision. No pressure while the cursor
    # covers label ink or the calibrated left edge.
    if 99<=pos[1]<=125:
        h=heading(actor.w,image)
        if h is None:
            masked=True
        else:
            dx=pos[0]-(h[1][:,0]-99)
            masked=bool(((dx>=-4)&(dx<=57)).any())
    else:
        h=heading(actor.w,image)
    if masked:
        if st.age>=HOLD or st.goal[0]<0:
            return zero,st._replace(code=8),zero
        goal=st.goal
        age=st.age+1
    else:
        if h is None:
            return zero,st._replace(code=8),zero
        index=match(h[0],st.kind,st.contact)
        if index is None:
            return zero,st._replace(code=9),zero
        goal=h[1][index]
        age=0
    proposed,nxt=actor.drive(st.pen,goal,pos,down)
    wave=proposed.copy()
    if masked:
        wave[2]=0.
    return wave,st._replace(pen=nxt,goal=goal,age=age),proposed
