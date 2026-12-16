"""R3VIEW. Current three-card display and motor recorder only.

The teacher may edit an example and click one of the three physical
positions. The model is given only a tensor of pixels plus a typed line.
There is no hidden answer, remembered word or object identity here.
"""
from pathlib import Path
import random
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ink_world import held,SIDE,STEPS,TOUCH,STOP
from link_runtime import Board
from link_cases import make_cards

SALT=541657
MANUAL=((7,35),(7,18),(16,9),(31,9),(39,17),(39,31))
SAMPLES=(
    ("Teach a name","My dog's name is Virello."),
    ("Identify","Who is this?"),
    ("Draw","Draw Virello."),
    ("Rename","Actually, my dog's name is Tosniva."),
    ("Draw again","Draw Tosniva."),
    ("Old name","Draw Virello."),
)


def points(a,b):
    x,y=a
    u,v=b
    n=max(1,abs(u-x),abs(v-y))
    for i in range(1,n+1):
        yield round(x+i*(u-x)/n),round(y+i*(v-y)/n)


def raster(tip):
    if not tip:
        raise ValueError("Draw a line first.")
    if any(not (0<=x<SIDE and 0<=y<SIDE) for x,y in tip):
        raise ValueError("Point outside the card.")
    m=torch.zeros(2,SIDE,SIDE)
    x,y=tip[0]
    m[:,y,x]=1.
    for a,b in zip(tip,tip[1:]):
        for x,y in points(a,b):
            m[0,y,x]=1.
    return m


class Cards:
    def __init__(self):
        self.photo=held(SALT,"open",16).photo
        self.idx=0
        self.deck(0)

    def deck(self,i):
        self.idx=i%8
        self.images=self.photo[[self.idx,8+self.idx,8+(self.idx+1)%8]].clone()
        if i==6:
            self.images[0]=raster(MANUAL)
        self.mark=0
        self.shown=True

    def point(self,where):
        if where not in (0,1,2):
            raise ValueError("Point to a visible position.")
        self.shown=True
        self.mark=where

    def rearrange(self):
        self.images=self.images[[1,2,0]].clone()
        self.shown=True
        self.mark=None

    def insert(self,line):
        value=raster(line)
        if value[0].sum()<3:
            raise ValueError("Draw a longer line.")
        self.images[0]=value
        self.point(0)

    def blank(self):
        self.shown=False
        self.mark=None

    def now(self):
        if not self.shown:
            return torch.zeros(1,3,3,SIDE,SIDE)
        i=self.mark if self.mark is not None else 0
        out=make_cards(self.images[None],torch.arange(3)[None],torch.tensor([i]))
        if self.mark is None:
            out[:,:,0].zero_()
        return out


def send(model,phrase,frame):
    answers,caps,sound,addr,record=model.show([phrase],frame)
    mode,choice,peak,write,go,film,cursor=record
    return dict(line=phrase,answer=answers[0],cap=caps[0],heard=sound[0],
                start=cursor[0].tolist(),film="".join(map(str,film[0].tolist())),
                go=go.item(),mode=mode.item(),chosen=choice.item(),
                focus=peak.item(),listened=write.item(),address=addr.item())


def positions(packet):
    """Show a simulator observation only. Do not simplify, fix or join gaps."""
    x,y=packet["start"]
    yield x,y,False
    down=False
    for v in map(int,packet["film"]):
        if v==STOP:
            break
        if v==TOUCH:
            down=True
        else:
            a,b=STEPS[v]
            x=max(0,min(SIDE-1,x+a))
            y=max(0,min(SIDE-1,y+b))
        yield x,y,down
