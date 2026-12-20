"""AWNING. Remember occluded parts of a tab on both halves of a Files visit."""
from typing import NamedTuple
import numpy as np
from bookplate_cell import State,doors,locate,header
from canopy_cell import METHODS,refresh,birth,locked


class Exposure(NamedTuple):
    state:State
    surface:object


class RoundTrip:
    def __init__(self,actor,rule):
        assert rule in METHODS
        self.actor=actor
        self.w=actor.w
        self.rule=rule

    def ready(self,previous=None):
        return Exposure(self.actor.ready(previous),None)

    def join(self,rgb,s):
        return self.actor.join(rgb,s.state)

    def move(self,rgb,x):
        s,surface=x
        zero=np.zeros(3,np.float32)
        def stop(code,reason,n=0):
            return zero,Exposure(s._replace(closed=code),surface),zero,reason,n
        if s.closed:
            return stop(s.closed,"closed")
        reading=np.array_equal(rgb[8,8],[116,76,51])
        if header(rgb)==1:
            return stop(5,"landing")
        if (not reading and header(rgb)!=0) or (s.viewed and not reading):
            return stop(3,"exit")
        if reading and not s.viewed and s.choice!=3:
            return stop(3,"wrong")
        if s.choice<0 or (reading and not s.viewed):
            # Calibrated file colour is a hard surface boundary.
            surface=None
            s=self.actor.take(rgb,s)
        if s.closed:
            return stop(s.closed,"decision")
        point=locate(rgb)
        if point is None:
            return stop(4,"cursor")
        view=rgb
        covered=0
        if self.rule!="now" and surface is not None:
            view,surface,covered=refresh(rgb,surface,point[0],self.rule=="flat")
            if view is None:
                return stop(4,"expired",covered)
        info=doors(self.w,view)
        if info is None:
            return stop(4,"corners",covered)
        xy,labels=info
        if self.rule!="now" and (surface is None or not np.array_equal(xy,surface.sites)):
            if covered:
                return stop(4,"conflict",covered)
            surface=birth(rgb,xy)
        targets=np.flatnonzero(labels==ord("WC F"[s.choice])-32)
        if len(targets)!=1:
            return stop(4,"title",covered)
        raw,page=self.actor.emit(s.page,xy[targets[0]],*point)
        return locked(raw,covered),Exposure(s._replace(page=page),surface),raw,"aim",covered
