"""Training and examiner side of a keyboard-operated workspace strip."""
from typing import NamedTuple
import numpy as np
import torch
from dial import SIDE,TAB,ENTER
import contract as io
from mini_windows import ICONS


PRACTICE=18711031
NORMAL=18731041
HARD=18751049
KINDS=("ordinary","missing","duplicate","dark","double")
LIMIT=14
COUNT=4096


class Deck(NamedTuple):
    tiles:torch.Tensor
    glow:torch.Tensor
    aim:torch.Tensor
    start:torch.Tensor
    mode:torch.Tensor


def make(origin,n,device="cpu",hard=False,plain=False,*,icons=(0,1,2,3),force=None):
    """Every central position is held out for the dim, translated test."""
    rng=np.random.default_rng(origin)
    mode=np.arange(n)%8
    mode=np.where(mode<4,0,mode-3)
    if plain:
        mode.fill(0)
    if force is not None:
        assert force in (0,1,2,3,4)
        mode.fill(force)
    assert len(set(icons))==4 and min(icons)>=0 and max(icons)<len(ICONS)
    # Fix icon order and starting focus independently of the held-out lighting.
    ids=rng.random((n,4)).argsort(1)
    ids[(mode[:,None]==1)&(ids==0)]=2
    ids[(mode[:,None]==2)&(ids==1)]=0
    start=rng.integers(4,size=n)
    aim=np.where(mode==0,(ids==0).argmax(1),-1)
    base=rng.uniform(.30,.70,size=(n,4,1,1,1)).astype(np.float32)
    tiles=np.broadcast_to(base,(n,4,3,SIDE,32)).copy()
    bounds=(.17,.32) if hard else (.50,.83)
    c=rng.uniform(*bounds,(n,4)).astype(np.float32)*rng.choice([-1.,1.],(n,4))
    delta=rng.choice([-2,2] if hard else [-1,0,1],size=(n,4,2))
    for i in range(n):
        for q in range(4):
            x,y=11+delta[i,q,0],4+delta[i,q,1]
            mask=ICONS[icons[ids[i,q]]]
            tiles[i,q,:,y:y+11,x:x+11][:,mask]=np.array([.5+.5*c[i,q],.5,.5-.5*c[i,q]])[:,None]
    glow=rng.uniform(.63,.90,(n,1)).astype(np.float32)
    glow*=rng.choice([-1.,1.],(n,1))
    colour=np.hstack((.5-.5*glow,.5+.5*glow,.5-.5*glow))
    return Deck(*(torch.as_tensor(v,device=device) for v in (tiles,colour,aim,start,mode)))


def paint(deck,position):
    """Return only light. A double or missing outline never identifies a valid choice."""
    u=torch.arange(4,device=position.device)
    main=position[:,None]==u[None]
    extra=(position[:,None]+2)%4==u[None]
    visible=(main&(deck.mode[:,None]!=3))|(extra&(deck.mode[:,None]==4))
    y=torch.arange(SIDE,device=u.device)
    x=torch.arange(32,device=u.device)
    rim=((y[:,None]-9).abs()>=8)|((x[None,:]-16).abs()>=8)
    rim=rim&((x[None,:]-16).abs()<=9)
    tint=visible[:,:,None,None,None]&rim
    field=torch.where(tint,deck.glow[:,None,:,None,None],deck.tiles)
    return field.permute(0,2,3,1,4).reshape(len(position),3,SIDE,128)


def ideal(deck):
    # Expert actions are training labels or scores. They are never policy inputs.
    return torch.where(deck.aim<0,0,1+(deck.start==deck.aim).long())


class Course(NamedTuple):
    focus:torch.Tensor
    chosen:torch.Tensor
    keys:torch.Tensor
    misses:torch.Tensor


def reset(deck):
    return Course(deck.start.clone(),torch.full_like(deck.start,-1),
                  deck.tiles.new_zeros(len(deck.start),io.LINES),torch.zeros_like(deck.start))


def action(s,proposal,drop):
    edge=proposal>s.keys
    omitted=edge.any(1)&(s.misses==0)&drop
    keys=proposal*(~omitted[:,None])
    tab=(keys[:,TAB]>s.keys[:,TAB])&(s.chosen<0)
    enter=(keys[:,ENTER]>s.keys[:,ENTER])&(s.chosen<0)
    # The environment accepts a wrong workspace too.
    return Course((s.focus+tab.long())%4,torch.where(enter,s.focus,s.chosen),keys,
                  s.misses+omitted.long())
