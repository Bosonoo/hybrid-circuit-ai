"""CANOPY. An opacity-aware surface inside the same visual reach transition.

Only the small menu reader changes. Registers are bounded. The examiner
never supplies cursor coordinates, which caption to follow or an action.
"""
from typing import NamedTuple
import numpy as np
from doorway_cell import doors,header
from keyway_cell import locate

# Offsets are relative to the measured corner. Calibrated as in doors().
DX,DY=np.asarray([(x,y) for y in range(5) for x in range(5)]+
                 [(x,y) for y in range(14,30) for x in range(10,18)],np.int32).T
METHODS=("now","flat","last")
LIMIT=8


class Layer(NamedTuple):
    sites:np.ndarray
    samples:np.ndarray
    age:np.ndarray


class Reach(NamedTuple):
    actor:tuple
    surface:object


def coords(sites):
    return (sites[:,0,None]-67+DX,sites[:,1,None]-22+DY)


def birth(rgb,centres):
    sites=centres.astype(np.int32)
    x,y=coords(sites)
    return Layer(sites,rgb[y,x],np.zeros(x.shape,np.uint8))


def refresh(rgb,layer,pos,flat):
    x,y=coords(layer.sites)
    covered=(abs(x-pos[0])<=4)&(abs(y-pos[1])<=4)
    colors=rgb[y,x]
    ages=np.zeros(x.shape,np.uint8)
    if not covered.any():
        return rgb,Layer(layer.sites,colors,ages),0
    ages[covered]=np.minimum(layer.age[covered]+1,LIMIT+1)
    colors[covered]=layer.samples[covered]
    update=Layer(layer.sites,colors,ages)
    if (ages>LIMIT).any():
        return None,update,int(covered.sum())
    view=rgb.copy()
    view[y[covered],x[covered]]=(228,235,240) if flat else colors[covered]
    return view,update,int(covered.sum())


def locked(command,covered):
    # The actuator never receives pressure from a reconstructed view.
    if not covered:
        return command
    z=command.copy()
    z[2]=0.
    return z


def perceive(actor,rgb,state,rule):
    """Initial menu only. Returns both learned motor current and permitted current."""
    s,surface=state
    zero=np.zeros(3,np.float32)
    def stop(why,masked=0):
        return zero,Reach(s._replace(closed=s.closed or 4),surface),zero,why,masked
    if s.closed:
        return stop("quiet")
    if header(rgb)!=0:
        return stop("header")
    point=locate(rgb)
    if point is None:
        return stop("pointer")
    view=rgb
    covered=0
    if rule!="now" and surface is not None:
        view,surface,covered=refresh(rgb,surface,point[0],rule=="flat")
        if view is None:
            return stop("expired",covered)
    layout=doors(actor.w,view)
    if layout is None:
        return stop("tabs",covered)
    xy,labels=layout
    if rule!="now" and (surface is None or not np.array_equal(xy,surface.sites)):
        if covered:
            return stop("conflict",covered)
        surface=birth(rgb,xy)
    which=np.flatnonzero(labels==ord("WC F"[s.choice])-32)
    if len(which)!=1:
        return stop("title",covered)
    raw,page=actor.emit(s.page,xy[which[0]],*point)
    new=Reach(s._replace(page=page),surface)
    return locked(raw,covered),new,raw,"aim",covered
