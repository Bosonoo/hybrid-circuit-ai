"""Public demonstration board. The layout contains no persistent word associations."""
from pathlib import Path
import random
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from way_world import maze,SIDE,CORNER
from way_cell import PATTERN,VOLT,SOURCE,BOUND,ARRIVE,WAIT
from studio_scene import CATALOG,path,canvas,TILE,INK,OCC
from flood_world import camera,ALPHA

IDLE="#173446"
WHITE="#F4FBF7"
MINT="#8FF2C6"
AQUA="#3EC6BD"
GOLD="#FFBD6A"
ROSE="#FF8171"
DEEP="#0B1926"
STREET="#33556A"
HUSH="#94ACBB"
UI="Segoe UI"
TYPE="Consolas"


def shade(v):
    if v<.0000001:
        return STREET
    x=min(1.,max(0.,(v/SOURCE)**.32))
    points=np.array([[51,85,106],[24,145,146],[112,233,187],[255,225,129]])
    m=min(2,int(3*x))
    c=points[m]+(3*x-m)*(points[m+1]-points[m])
    return "#%02x%02x%02x"%tuple(c.astype(int))


RAMP=[shade(SOURCE*(n/512.)**3) for n in range(513)]


def hue(v):
    return RAMP[max(0,min(512,round(512*(max(v,0.)/SOURCE)**(1./3.))))]


def disk(c,x,y,r,fill,outline="",width=1):
    c.create_oval(x-r,y-r,x+r,y+r,fill=fill,outline=outline,width=width)


def icon(c,bits,x,y,a,color):
    d=a/TILE
    for k in np.flatnonzero(bits):
        u=x+(k%TILE-7.5)*d
        v=y+(k//TILE-7.5)*d
        r=max(.7,d*.61)
        c.create_rectangle(u-r,v-r,u+r,v+r,width=0,fill=color)


class Board:
    def __init__(self,seed=241769,page=0):
        self.seed=seed
        self.original,self.other,self.none,self.keys=maze(random.Random(seed))
        self.keys[4]=-1
        self.bits=[path(p) for p in CATALOG[page*3:page*3+3]]
        self.index=0
        self.overrides={}
        self.focus=self.slot[0]
        self.black=False
        self.redraw()

    @property
    def slot(self):
        return tuple(int(np.flatnonzero(self.keys==i)[0]) for i in range(2))

    def redraw(self):
        blocks=(self.original,self.other,self.none)[self.index].copy()
        for (x,y),z in self.overrides.items():
            blocks[y,x]=z
        self.grid=blocks
        self.rgb=camera(blocks[None],np.random.default_rng(887+int(self.seed)))
        self.open=[(int(x),int(y)) for y,x in np.argwhere(self.grid==0)]

    def gates(self,mode=None):
        self.index=int(mode) if mode is not None else int(self.index==0)
        self.redraw()

    def trade(self):
        self.keys=np.where(self.keys==0,1,np.where(self.keys==1,0,self.keys))
        self.focus=None

    def photo(self):
        u=torch.zeros(1,2,9,256)
        if not self.black:
            for k,s in enumerate(self.keys):
                if s>=0:
                    u[0,1,k]=torch.from_numpy(self.bits[s])
            if self.focus is not None:
                u[0,0,self.focus,2*TILE+2]=1.
        return canvas(u)

    def wall(self,x,y,block,position):
        if (x,y)==position or not 1<=x<=46 or not 1<=y<=46:
            return False
        self.overrides[(x,y)]=int(block)
        self.redraw()
        return True


def fit(pad):
    w,h=pad.winfo_width(),pad.winfo_height()
    side=max(1.,min(w-24,h-13))
    return (w-side)/2,(h-side)/2,side/SIDE


def point(pad,event):
    a,b,z=fit(pad)
    return int((event.x-a)//z),int((event.y-b)//z)


def paint(pad,world,at,voltage,trail):
    pad.delete("all")
    if pad.winfo_width()<30:
        return
    a,b,z=fit(pad)
    def xy(i,j):
        return a+(i+.5)*z,b+(j+.5)*z
    for i in range(1,48,2):
        for j in range(1,48,2):
            u,v=xy(i,j)
            pad.create_rectangle(u,v,u+1,v+1,fill="#254353",width=0)
    # Voltage is the actual scalar at each cell, with a fixed nonlinear palette.
    for i,j in world.open:
        x,y=xy(i,j)
        r=z*.55
        pad.create_rectangle(x-r,y-r,x+r,y+r,width=0,fill=hue(voltage[j,i]))
    for j,i in np.argwhere((world.original!=world.other)&(world.grid>0)):
        x,y=xy(i,j)
        pad.create_rectangle(x-.47*z,y-.8*z,x+.47*z,y+.8*z,width=0,fill=ROSE)
        pad.create_line(x,y-.43*z,x,y+.43*z,width=2,fill=DEEP)
    if len(trail)>1:
        p=[xy(*pt) for pt in trail]
        pad.create_line(*p,fill=DEEP,width=max(3,z*.45),joinstyle="round")
        pad.create_line(*p,fill=GOLD,width=max(2,z*.24),joinstyle="round")
    if not world.black:
        for k in CORNER:
            i,j=(k%3)*16+8,(k//3)*16+8
            x,y=xy(i,j)
            charge=float(voltage[j,i])
            disk(pad,x,y,3.5*z,IDLE,GOLD if charge>.10 else HUSH,2)
            icon(pad,world.bits[world.keys[k]],x,y,z*4.9,WHITE)
            if k==world.focus:
                disk(pad,x+z*2.3,y-z*2.4,max(3.,z*.6),ROSE,DEEP,2)
    x,y=xy(*at)
    disk(pad,x,y,z*.88,DEEP,GOLD,2)
    disk(pad,x,y,z*.32,GOLD)


def inkpad(c,trace):
    c.delete("all")
    z=min(c.winfo_width(),c.winfo_height())/48.
    a,b=(c.winfo_width()-48*z)/2,(c.winfo_height()-48*z)/2
    for i in (8,16,24,32,40):
        c.create_line(a+i*z,b,a+i*z,b+48*z,fill="#1C3948")
        c.create_line(a,b+i*z,a+48*z,b+i*z,fill="#1C3948")
    if not trace:
        c.create_text(c.winfo_width()/2,c.winfo_height()/2,fill=HUSH,
                      text="No strokes yet",font=(UI,-13))
    for i,j,k in trace:
        if k is not None:
            x,y=a+(i+.5)*z,b+(j+.5)*z
            c.create_rectangle(x-z*.6,y-z*.6,x+z*.6,y+z*.6,width=0,fill=MINT)
