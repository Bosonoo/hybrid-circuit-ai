"""Optical priors for one artificial font, known visual rhythm and colours.

No application object, key labels, positions supplied by the host or decisions
on which alphabet character is required. Expose the same representation to
both small controllers. The layout can move along the sampling lattice.
"""
from typing import NamedTuple
import numpy as np

# An internal retinotopic grid, including blank space and non-key lettering.
CENTRES=np.array([(32*j,293+32*k) for k in range(3) for j in range(1,25)],np.float32)
OFF=np.arange(-12,12)
PX=CENTRES[:,0,None,None].astype(int)+OFF
PY=CENTRES[:,1,None,None].astype(int)+OFF[:,None]
CHROMA=(24,80,160),(187,50,90)


class View(NamedTuple):
    cue: np.ndarray
    field: np.ndarray
    position: np.ndarray
    pressed: float


def receptor(x):
    # One contrast level per two by two subfield. Per-patch normalisation
    # removes the mean and accommodates a slightly different size or weight.
    z=x.astype(np.float32).reshape(-1,12,2,12,2).mean((2,4)).reshape(-1,144)
    z=z.mean(1,keepdims=True)-z
    return z/np.sqrt(np.square(z).sum(1,keepdims=True)+2500)


def aperture(rgb):
    if rgb.shape!=(450,800,3) or rgb.dtype!=np.uint8:
        raise ValueError("expected an 800 by 450 RGB frame")
    return receptor(rgb[137:161,46:70,1])[0],receptor(rgb[PY,PX,1])


def cursor(rgb):
    # The down circle remains red even over an illuminated blue key.
    # Inspect the full visible image. Do not infer the location from a label.
    for pressed,(a,b,c) in reversed(list(enumerate(CHROMA))):
        ix=np.flatnonzero(rgb[:,:,0]==a)
        if not len(ix):
            continue
        y,x=np.divmod(ix,800)
        take=(rgb[y,x,1]==b)&(rgb[y,x,2]==c)
        if take.sum()<4:
            continue
        u,v=x[take],y[take]
        if np.ptp(u)>18 or np.ptp(v)>18:
            continue
        return np.array(((u.min()+u.max()+1)*.5,(v.min()+v.max()+1)*.5),np.float32),float(pressed)
    return np.zeros(2,np.float32),-1.


def see(rgb):
    return View(*aperture(rgb),*cursor(rgb))


def features(error,held):
    d=np.linalg.norm(error,axis=-1)
    x,y=error[...,0],error[...,1]
    return np.stack([np.tanh(v/k) for v in (x,y) for k in (2,6,24,96)]+
                    [np.tanh(d/k) for k in (2,4,8,20,80)]+[np.asarray(held),np.ones_like(d)],-1).astype(np.float32)
