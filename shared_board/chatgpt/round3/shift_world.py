"""R3SHIFT. Pictures only at every step, no mapped obstacles at inference."""
from dataclasses import dataclass
from pathlib import Path
import sys

import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from flood_world import Scene,layout,N,VECTORS,WAIT,ARRIVE,fingerprint,ALPHA
from shift_cell import LAWS

SALTS=(105763,917963)
STYLES=("still","early","turn","flash","sealed")
LIMIT=220
WALK=5
BEAT=19
PERIOD=13


def selected(law,style):
    if law in ("live","cold","stuck"):
        return True
    return style in (("turn","flash") if law=="literal" else ("still","flash"))


@dataclass
class SceneChange:
    old: Scene
    new: Scene
    kind: str
    noise: torch.Tensor
    specks: torch.Tensor

    def proof(self):
        return fingerprint(self.old.photo,self.new.photo,self.old.cell,self.new.cell,
                      self.old.start,self.old.depth,self.new.depth,self.noise,self.specks)

    def to(self,dev):
        return Movies(self,dev)


class Movies:
    def __init__(self,deck,dev):
        self.a=deck.old.photo.to(dev)
        self.b=deck.new.photo.to(dev)
        self.position=torch.as_tensor(deck.old.start,device=dev)
        self.moves=torch.tensor((*VECTORS,(0,0),(0,0)),device=dev)
        self.current=torch.as_tensor(deck.old.cell,device=dev)
        self.later=torch.as_tensor(deck.new.cell,device=dev)
        self.noise=deck.noise.to(dev)
        self.specks=deck.specks.to(dev)
        self.kind=deck.kind

    def frame(self,t,who):
        photo=torch.where(who[:,None,None,None],self.b,self.a)
        pic=(photo+self.noise[t%PERIOD]).clamp(0,1)
        if self.kind=="flash" and t%7==4:
            # One flash, anywhere on the camera, for one update.
            pic=torch.where(self.specks[(t//7)%PERIOD],1.-photo,pic)
        return pic


def scene(salt,kind):
    assert kind in STYLES
    old=layout(salt,"fork")
    altered=old
    if kind=="sealed":
        altered=layout(salt,"sealed")
    elif kind!="still":
        def turn(x):
            return np.roll(x,N//2,0)
        altered=Scene(old.photo.roll(N//2,0),turn(old.cell),turn(old.start),turn(old.depth))
    assert np.array_equal(old.start,altered.start)
    expected={"still":0,"sealed":1}.get(kind,2)
    assert ((altered.photo!=old.photo).any(-1).sum((1,2))==expected).all()
    g=torch.Generator().manual_seed(salt+38119)
    n,h,w,c=old.photo.shape
    # Same light disturbance in both halves, including the isolated flashes.
    noise=.026*torch.rand(PERIOD,n//2,h,w,c,generator=g)-.013
    noise=noise.repeat(1,2,1,1,1)
    index=torch.randint(h*w,(PERIOD,n//2,1),generator=g)
    spark=torch.zeros(PERIOD,n//2,h*w,dtype=torch.bool).scatter_(-1,index,True)
    spark=spark.reshape(PERIOD,n//2,h,w,1).repeat(1,2,1,1,1)
    return SceneChange(old,altered,kind,noise,spark)


def switches(kind,step,moves):
    if kind=="still":
        return moves<0
    if kind=="early":
        return (moves>=0)&(step>=BEAT)
    return moves>=WALK


if __name__=="__main__":
    torch.set_num_threads(1)
    for salt in SALTS:
        for style in STYLES:
            plan=scene(salt,style)
            frames=plan.to("cpu")
            who=torch.zeros(N,dtype=torch.bool)
            for t in (0,1,4,BEAT,70,120):
                assert frames.frame(t,who).shape==plan.old.photo.shape
            print(salt,style,plan.proof())
