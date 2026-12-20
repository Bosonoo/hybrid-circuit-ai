"""A current on the pending glyph, active only on a simulated pen surface.

No letters, stroke exemplars or cursor trajectories are stored here.
Only the current contact, elapsed letter time and calibration persist.
"""
from typing import NamedTuple
import numpy as np

STEPS=96
BANDS=30
RIDGE=1.e-4
COUNT=27
GATE=(27,120,91)
LEFT=(91,180,140)
NEXT=(168,79,34)
UP=(24,80,160)
DOWN=(187,50,90)
BASE=32
DIM=2+2*BANDS
SIZE=COUNT*DIM*5+4
WAIT=180
LIMIT=16


def wave(t):
    u=np.asarray(t,dtype=float).reshape(-1,1)/STEPS
    drive=2*np.pi*u*np.arange(1,BANDS+1)[None]
    return np.concatenate([np.ones_like(u),u,np.cos(drive),np.sin(drive)],1)


def coil(seed):
    # Basis change only. No ordering or spelling labels.
    return np.linalg.qr(np.random.default_rng(55123+seed).normal(size=(COUNT,COUNT)))[0]


def letter(code):
    i=int(code)+32
    if i==32:
        return 26
    if 65<=i<=90 or 97<=i<=122:
        return (i|32)-97
    return -1


def detect(rgb):
    # Identical pointer colours, geometry and sampling lattice to the typing lab.
    y,x=np.where((rgb[::4,::4,0]==24)|(rgb[::4,::4,0]==187))
    if len(x)==0:
        return None
    y=4*y
    x=4*x
    px=rgb[y,x]
    red=(px[:,0]==187)&(px[:,1]==50)&(px[:,2]==90)
    blue=(px[:,0]==24)&(px[:,1]==80)&(px[:,2]==160)
    if red.any()==blue.any():
        return None
    j=int((red|blue).argmax())
    return np.array([x[j]+4,y[j]+4])-np.array([
        int((rgb[y[j],max(0,x[j]-4):x[j],0]==px[j,0]).sum()),
        int((rgb[max(0,y[j]-4):y[j],x[j],0]==px[j,0]).sum())]),int(red.any())


def active(rgb):
    return tuple(rgb[2,2])==GATE and tuple(rgb[2,-3])==GATE


def markers(rgb):
    green=(rgb[...,0]==LEFT[0]) & (rgb[...,1]==LEFT[1]) & (rgb[...,2]==LEFT[2])
    brown=(rgb[...,0]==NEXT[0]) & (rgb[...,1]==NEXT[1]) & (rgb[...,2]==NEXT[2])
    def peaks(a):
        y,x=np.where(a)
        if not len(y):
            return []
        out=[]
        for r in np.unique(y):
            q=x[y==r]
            if len(q)==9 and q.max()-q.min()==8:
                out.append((int(q.min()+4),int(r)))
        return out
    pairs=[(x,y,d-x) for x,y in peaks(green) for d,row in peaks(brown) if y==row and 20<=d-x<=44]
    # Two redundant marks. The left end of the paper is always above the
    # bottom calibration row, even when the pointer covers the upper one.
    valid=[(x,y+26 if y<292 else y-139,s) for x,y,s in pairs]
    if len(set(valid))!=1:
        return None
    return valid[0]


class State(NamedTuple):
    origin:tuple=()
    approach:int=0
    slot:int=0
    beat:int=-1
    contact:int=-1
    failed:int=0


class Print:
    def __init__(self,w,seed,control="full"):
        assert w.shape==(SIZE,) and np.isfinite(w).all()
        assert control in ("full","rotate","drift","off")
        self.silent=control=="off"
        self.drift=control=="drift"
        self.rotate=control=="rotate"
        self.form=coil(seed).astype(np.float32)
        self.reg=w[-4:].reshape(2,2)
        self.coeff=w[:-4].reshape(COUNT,DIM*5)
        self.wave=wave(np.arange(STEPS)).astype(np.float32)

    def tick(self,rgb,s,c):
        # c is a single pending text contact, before any physical edit.
        zero=np.zeros(3,np.float32)
        if s.failed:
            return zero,s
        if not active(rgb):
            return zero,s._replace(failed=1)
        if self.silent:
            return zero,s
        hit=detect(rgb)
        if hit is None:
            return zero,s._replace(failed=2)
        xy,down=hit
        if not s.origin:
            data=markers(rgb)
            if data is None:
                return zero,s._replace(failed=3)
            s=s._replace(origin=data)
        x,y,pitch=s.origin
        here=np.array([x+pitch*s.slot,y])-xy
        scale=pitch/BASE
        level=0.
        if s.beat<0:
            if s.approach>=WAIT:
                return zero,s._replace(failed=4)
            if np.linalg.norm(here)>1. or down:
                vel=here @ self.reg
                return bounded(vel,level),s._replace(approach=s.approach+1)
            s=s._replace(beat=0)
        k=letter(c)
        if k<0 or s.slot>=LIMIT or s.contact not in (-1,k):
            return zero,s._replace(failed=5)
        if self.rotate and k!=26:
            k=(k+1)%26
        blend=self.form[k] @ self.coeff
        v=self.wave[s.beat] @ blend.reshape(DIM,5)
        vel=v[2:4]*scale
        if not self.drift:
            vel=vel+(here+v[:2]*scale) @ self.reg
        level=float(v[4])
        if s.beat+1>=STEPS:
            tail=s._replace(beat=0,slot=s.slot+1,contact=-1)
            if down or level>=.65:
                return zero,tail._replace(failed=6)
        else:
            tail=s._replace(beat=s.beat+1,contact=letter(c))
        return bounded(vel,level),tail


def bounded(vel,level):
    x=float(vel[0])
    y=float(vel[1])
    gain=6./max(6.,(x*x+y*y)**.5)
    return np.array([x*gain,y*gain,min(1.,max(0.,level))],np.float32)
