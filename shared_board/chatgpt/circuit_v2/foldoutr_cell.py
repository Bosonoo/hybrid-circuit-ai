"""FOLDOUTR. A temporary electrical template learned from two aligned views.

Only light and earlier contacts. No font, answer, known string, or hidden
target cell identity enters the teaching function.
"""
from typing import NamedTuple
import numpy as np
from keyway_cell import normal
from foldout_cell import ROWS,CUE,LIMIT,strip,letters


class Pair(NamedTuple):
    template:np.ndarray
    count:np.ndarray


def fields(rgb):
    if rgb.dtype!=np.uint8 or rgb.shape!=(450,800,3):return None
    if not (rgb[91,[61,708]]==CUE).all():return None
    if not (rgb[5,[16,700]]==(96,65,126)).all():return None
    length=[strip(rgb,y,LIMIT)for y in ROWS]
    if None in length or not length[0]:return None
    pieces=[]
    for k,(y,n)in enumerate(zip(ROWS,length,strict=True)):
        if n and k and length[k-1]!=LIMIT:return None
        x=rgb[y:y+16,80:80+n*8,1].reshape(16,n,8).transpose(1,0,2)
        pieces.append(x)
    return normal(255-np.concatenate(pieces))


def currents(earlier,x):
    assert np.isfinite(earlier).all() and earlier.shape==(129,190)
    return (x@earlier).reshape(len(x),2,95).max(1)


def imprint(earlier,before,after):
    left,right=fields(before),fields(after)
    if left is None or right is None or len(left)!=len(right):return None
    source=currents(earlier,left).argmax(1)
    total=np.zeros((95,129),dtype=np.float32)
    np.add.at(total,source,right)
    length=np.linalg.norm(total,axis=1,keepdims=True)
    return Pair((total/np.maximum(length,1.e-12)).T.copy(),np.bincount(source,minlength=95).astype(np.int32))


def read(familiar,x,pair=None):
    response=familiar
    if pair is not None:
        # A silent contact does not vote against a learned column.
        new=x@pair.template
        new[:,pair.count==0]=-np.inf
        response=np.maximum(familiar,new)
    return letters(response.argmax(1))


def observe(earlier,rgb,pair=None):
    x=fields(rgb)
    return None if x is None else read(currents(earlier,x),x,pair)
