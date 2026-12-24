"""A continuing oscillator, position feedback and pressure. No teaching paths here."""
from typing import NamedTuple
import numpy as np
from penname_cell import active,bounded,detect,LEFT,NEXT

WIDTH=12
BANDS=64
DIM=2+2*BANDS
BEATS=320
WAIT=170
COUNT=DIM*5*WIDTH+4
ARMS=("live","drift","shift","rest")


def contacts(seed):
    return np.linalg.qr(np.random.default_rng(924316+seed).normal(size=(WIDTH,WIDTH)))[0]


def rings():
    theta=np.arange(1,BANDS+1)*2*np.pi/BEATS
    return np.column_stack((np.cos(theta),np.sin(theta)))


def register(rgb):
    # A redundant upper and lower horizontal mark. Their separation gives
    # size, their midpoint gives the intended free space. No specific shape.
    y,x=np.where((rgb[...,0]==LEFT[0])|(rgb[...,0]==NEXT[0]))
    samples=rgb[y,x]
    picks=[]
    for colour in (LEFT,NEXT):
        match=(samples==colour).all(1)
        v={}
        for r in np.unique(y[match]):
            line=x[match & (y==r)]
            if len(line)==9 and line[-1]-line[0]==8:v[int(r)]=int(line[4])
        picks.append(v)
    a,b=picks
    triples={(int((a[r]+b[r])//2),int(r+96 if r<225 else r-96),int(b[r]-a[r]))
                for r in a.keys() & b.keys() if 60<=b[r]-a[r]<=132}
    return next(iter(triples))if len(triples)==1 else None


class Live(NamedTuple):
    frame:tuple
    prepare:int
    age:int
    failed:int
    waves:np.ndarray
    goal:np.ndarray


def create(drive):
    assert drive.shape==(WIDTH,)and np.isfinite(drive).all()
    wave=np.zeros((BANDS,2),np.float64)
    wave[:,0]=1.
    return Live((),0,-1,0,wave,drive.copy())


class Pen:
    def __init__(self,weights,i,arm):
        assert weights.shape==(COUNT,) and arm in ARMS and i in (1,2,3)
        self.arm=arm
        # Fixed change of basis once, leaving a dense array of couplings.
        self.link=(contacts(i)@weights[:-4].reshape(WIDTH,-1)).astype("f4")
        self.correct=weights[-4:].reshape(2,2)
        self.ring=rings()

    def tick(self,rgb,s):
        idle=np.zeros(3,"f4")
        if s.failed or s.age==BEATS:return idle,s
        if self.arm=="rest" or not s.goal.any():return idle,s
        if not active(rgb):return idle,s._replace(failed=1)
        body=detect(rgb)
        if body is None:return idle,s._replace(failed=2)
        pointer,pressed=body
        if not s.frame:
            origin=register(rgb)
            if origin is None:return idle,s._replace(failed=3)
            s=s._replace(frame=origin)
        x,y,width=s.frame
        error=np.asarray([x,y])-pointer
        if s.age<0:
            if s.prepare>=WAIT:return idle,s._replace(failed=4)
            if float(error@error)>1. or pressed:
                return bounded(error@self.correct,0.),s._replace(prepare=s.prepare+1)
            s=s._replace(age=0)
        goal=np.roll(s.goal,1) if self.arm=="shift" else s.goal
        # A clock and oscillating pairs multiply the intent before the hand.
        charge=np.empty(DIM,"f4")
        charge[:2]=(1.,s.age/BEATS)
        charge[2:]=s.waves.ravel()
        values=charge @ (goal @ self.link).reshape(DIM,5)
        scale=width/100.
        vel=values[2:4]*scale
        if self.arm!="drift":vel=vel+(error+values[:2]*scale)@self.correct
        p,q=self.ring.T
        c,d=s.waves.T
        change=np.empty_like(s.waves)
        change[:,0]=p*c-q*d
        change[:,1]=q*c+p*d
        return bounded(vel,values[4]),s._replace(age=s.age+1,waves=change)
