"""A four-current adjustment for a learned hand on release-activated keys."""
import numpy as np
from porthole_cell import advance
from porthole_light import features

ARMS=("centre","takeoff","placement","joint","reverse","fixed")


def mix(pair,arm):
    u,v=pair
    assert arm in ARMS
    if arm=="fixed":return np.array([[9.,0.],[6.,0.]],np.float32)
    return np.array([u*int(arm in ("placement","joint","reverse")),
        v*int(arm in ("takeoff","joint","reverse"))*(-1 if arm=="reverse"else 1)],np.float32)


def motion(params,kind,old,aim,pos,down,pair):
    # The input is the place selected from the visible caps by the original hand.
    # The cancellation input is absent during approach, for both outcomes.
    return advance(params,kind,features((aim+pair[0])-pos,down),old)


def withdraw(pair,down,permission):
    dx,dy=pair[1]
    gate=np.asarray(permission,dtype=np.float32)*down
    return np.stack((dx*gate,dy*gate,np.zeros_like(gate)),axis=-1).astype(np.float32)
