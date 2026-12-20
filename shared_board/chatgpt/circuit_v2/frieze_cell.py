"""Three pressure and motion levels from an oscillator, a contact and a visible hand.

This transition has no dependency on the example drawings, camera geometry
from the environment object, training code, episode number or grade.
"""
from typing import NamedTuple
import numpy as np
from penname_cell import detect,active,LEFT,NEXT,bounded

CYCLE=448
BANDS=140
COUNT=12
DIM=2+2*BANDS
CHARGE=COUNT*DIM*5
SLOTS=6
SIZE=CHARGE+SLOTS*2+4
LIMIT=4000
OPTIONS=("full","drift","rotate")


def phase():
    u=np.arange(CYCLE,dtype=float).reshape(-1,1)/CYCLE
    w=u*(2*np.pi*np.arange(1,BANDS+1))
    # First and last ramps sum to a constant, and allow independent endpoints.
    return np.column_stack([1.-u,u,np.cos(w),np.sin(w)])


def code(seed,width):
    return np.linalg.qr(np.random.default_rng(321101+seed).normal(size=(width,width)))[0]


def calibration(rgb):
    def find(color):
        y,x=np.where(rgb[:,:,0]==color[0])
        keep=np.all(rgb[y,x]==color,axis=1)
        y,x=y[keep],x[keep]
        ans={}
        for j in np.unique(y):
            v=x[y==j]
            if len(v)==9 and v[-1]-v[0]==8:
                ans[int(j)]=int(v[4])
        return ans
    l,r=find(LEFT),find(NEXT)
    seen={(l[y],y+146 if y<211 else y-146,r[y]-l[y])
          for y in l.keys()&r.keys() if 210<=r[y]-l[y]<=266}
    return next(iter(seen)) if len(seen)==1 else ()


class Charge(NamedTuple):
    strengths:np.ndarray
    slot:int=0
    beat:int=-1
    skin:tuple=()
    failed:int=0
    elapsed:int=0


class Hand:
    def __init__(self,weights,seed,mode="full"):
        if weights.shape!=(SIZE,) or not np.isfinite(weights).all() or mode not in OPTIONS:
            raise ValueError("invalid hand")
        self.mode=mode
        self.w=weights[:CHARGE].reshape(COUNT,DIM*5)
        self.contact=code(seed,COUNT).astype(np.float32)
        self.spots=code(seed,SLOTS).astype(np.float32) @ weights[CHARGE:-4].reshape(SLOTS,2)
        self.feedback=weights[-4:].reshape(2,2)
        self.time=phase().astype(np.float32)

    def start(self,sites):
        x=np.asarray(sites,np.float32)
        assert x.shape==(SLOTS,COUNT) and np.isfinite(x).all()
        if self.mode=="rotate":
            x=x.copy()
            x[:,6:]=np.roll(x[:,6:],1,axis=1)
        return Charge(x @ self.contact)

    def tick(self,rgb,s):
        zero=np.zeros(3,np.float32)
        if s.failed or s.slot>=SLOTS:
            return zero,s
        if s.elapsed>=LIMIT or not active(rgb):
            return zero,s._replace(failed=1)
        point=detect(rgb)
        if point is None:
            return zero,s._replace(failed=2)
        xy,down=point
        if not s.skin:
            s=s._replace(skin=calibration(rgb))
            if not s.skin:
                return zero,s._replace(failed=3)
        x,y,pitch=s.skin
        s=s._replace(elapsed=s.elapsed+1)
        error=np.array([x,y])+pitch*self.spots[s.slot]-xy
        if s.beat<0:
            if np.hypot(*error)>1. or down:
                return bounded(error @ self.feedback,0.),s
            s=s._replace(beat=0)
        wave=(s.strengths[s.slot] @ self.w).reshape(DIM,5)
        u=self.time[s.beat] @ wave
        scale=pitch/244.
        delta=scale*u[2:4]
        if self.mode!="drift":
            delta=delta+(error+scale*u[:2]) @ self.feedback
        if s.beat+1==CYCLE:
            if down or u[4]>=.65:
                return zero,s._replace(failed=4)
            next_s=s._replace(slot=s.slot+1,beat=-1)
        else:
            next_s=s._replace(beat=s.beat+1)
        return bounded(delta,u[4]),next_s
