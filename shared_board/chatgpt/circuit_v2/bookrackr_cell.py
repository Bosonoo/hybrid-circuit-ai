"""BOOKRACKR. Sparse local coincidence instead of an additive temporal preference."""
import numpy as np
from bookrack_cell import WIDTH,pieces,read
from bookrackr_cases import (VOCAB,DECAY,RIDGE,PROJECTION,HORIZON,SEED,FITS)

# Addresses and signs of local links are fixed. No word or label is special.
def binding(left,right,distance,directional):
    if not directional and left>right:
        left,right=right,left
    z=((left*VOCAB+right)*HORIZON+distance)^PROJECTION
    z=((z^(z>>16))*0x7feb352d)&0xffffffff
    z=((z^(z>>15))*0x846ca68b)&0xffffffff
    z^=z>>16
    return VOCAB+z%VOCAB,(-1. if (z//VOCAB)%2 else 1.)


def address(words,directional):
    recent=[]
    for word in words:
        for b in word:
            yield b,1./len(word)
        for d,other in enumerate(reversed(recent),1):
            w=DECAY**(d-1)/(len(word)*len(other))
            for a in other:
                for b in word:
                    k,s=binding(a,b,d,directional)
                    yield k,s*w
        recent.append(word)
        if len(recent)>HORIZON:
            recent.pop(0)
    yield WIDTH-1,1.


def cues(rows,directional):
    x=np.zeros((len(rows),WIDTH))
    for u,row in enumerate(rows):
        for k,v in address(row,directional):
            x[u,k]+=v
    return x


def fit(rows,labels,i):
    y=np.eye(3)[labels]*2.-1.
    rnd=y[np.random.default_rng(SEED+997*i).permutation(len(y))]
    result={}
    for m in FITS:
        x=cues(rows,m!="uniform")
        w=np.linalg.solve(x@x.T+np.eye(len(y))*RIDGE,rnd if m=="shuffled" else y)
        result[m]=x.T@w
    return result


def policy(rows,weights,mode):
    from bookrackr_cases import WAIT
    y=np.zeros((len(rows),3))
    for j,row in enumerate(rows):
        for k,v in address(row,mode!="uniform"):
            y[j]+=weights[mode][k]*v
    s=np.sort(y,axis=1)
    assert np.isfinite(y).all()
    return np.where(s[:,2]-s[:,1]>1.e-9,y.argmax(1),WAIT).tolist(),y
