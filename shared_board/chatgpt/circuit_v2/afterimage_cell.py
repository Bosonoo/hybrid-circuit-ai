"""AFTERIMAGE. Transient optical state at a moving pointer, never an OS adapter."""
from typing import NamedTuple
import numpy as np

from keyway_cell import locate
from doorway_cell import doors
from bookplate_cell import State

RADIUS=10
SIDE=2*RADIUS+1
MARK=4
MAXAGE=12
EXPIRED=MAXAGE+1
CURRENTS=SIDE*SIDE*4+5


class Surface(NamedTuple):
    xy:np.ndarray
    header:np.ndarray
    light:np.ndarray
    age:np.ndarray


class Frame(NamedTuple):
    page:tuple
    levels:object
    choice:int
    closed:int
    viewed:bool
    first:int
    light:object
    surface:Surface


def unlit():
    return Surface(np.full(2,-100,dtype=np.int16),np.zeros(3,np.uint8),
                   np.zeros((SIDE,SIDE,3),np.uint8),np.full((SIDE,SIDE),EXPIRED,np.uint8))


def advance(rgb,point,s):
    """Max applied travel is six, leaving a 4 + 6 radius for retained detail."""
    if point is None:
        return unlit()
    where=point[0].astype(np.int16)
    header=rgb[8,8].copy()
    x,y=map(int,where)
    h,w=rgb.shape[:2]
    lx,ly=x-RADIUS,y-RADIUS
    left,right=max(lx,0),min(lx+SIDE,w)
    top,base=max(ly,0),min(ly+SIDE,h)
    light=np.zeros_like(s.light)
    age=np.full_like(s.age,EXPIRED)
    a,b=slice(top-ly,base-ly),slice(left-lx,right-lx)
    light[a,b]=rgb[top:base,left:right]
    age[a,b]=0
    middle=slice(RADIUS-MARK,RADIUS+MARK+1)
    age[middle,middle]=EXPIRED
    light[middle,middle]=0
    dx,dy=map(int,where-s.xy)
    if max(abs(dx),abs(dy))<=RADIUS-MARK and np.array_equal(s.header,header):
        ix=slice(middle.start+dx,middle.stop+dx)
        iy=slice(middle.start+dy,middle.stop+dy)
        prior=s.age[iy,ix]
        old=s.light[iy,ix]
        age[middle,middle]=np.minimum(prior+1,EXPIRED)
        light[middle,middle]=np.where((prior<MAXAGE)[...,None],old,0)
    return Surface(where,header,light,age)


def covered(rgb,s):
    x,y=map(int,s.xy)
    if not (MARK<=x<rgb.shape[1]-MARK and MARK<=y<rgb.shape[0]-MARK):
        return rgb
    cut=slice(RADIUS-MARK,RADIUS+MARK+1)
    use=s.age[cut,cut]<=MAXAGE
    if not use.any():
        return rgb
    copy=rgb.copy()
    target=copy[y-MARK:y+MARK+1,x-MARK:x+MARK+1]
    target[use]=s.light[cut,cut][use]
    return copy


def aim(w,rgb,k):
    info=doors(w,rgb)
    if info is None or k not in (0,1,3):
        return None
    points,labels=info
    positions=np.flatnonzero(labels==ord("WC F"[k])-32)
    return points[positions[0]] if len(positions)==1 else None


class Retina:
    """One numerical state, unchanged intent, glyphs, movement and typing.

    The optical hold ends when the marked menu disappears. Idle and released
    menu states have no current that can direct the next independent menu.
    """
    def __init__(self,desk,enabled):
        self.desk=desk
        self.enabled=enabled
        self.w=desk.w
        self.net=desk.net
        self.port=desk.port
        self.join=desk.join
        self.act=desk.act

    def ready(self,previous=None):
        return Frame(*self.desk.ready(previous),unlit())

    def move(self,rgb,s):
        value,now=self.desk.move(rgb,State(*s[:-1]))
        point=locate(rgb) if not s.closed and now.closed in (0,4) else None
        shadow=advance(rgb,point,s.surface)
        if self.enabled and point is not None and now.closed==4 and now.choice in (0,1,3):
            cached=covered(rgb,shadow)
            aim0=aim(self.w,cached,now.choice)
            if aim0 is not None:
                # Reuse the ordinary movement computation. A remembered
                # patch alone cannot close a contact.
                test,page=self.desk.emit(now.page,aim0,*point)
                if test[2]>=.65:
                    now=now._replace(closed=7)
                else:
                    value=test
                    now=now._replace(page=page,closed=0)
        if now.closed:
            shadow=unlit()
        return value,Frame(*now,shadow)
