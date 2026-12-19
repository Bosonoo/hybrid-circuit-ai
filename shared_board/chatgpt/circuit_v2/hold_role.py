"""Forward-only arithmetic for two revised PARCELR cells in the image interpreter.

The visual runtime has Pillow and NumPy. Verify against the PyTorch training
implementation before accepting any trial. No text database or simulator.
"""
from typing import NamedTuple
import numpy as np


class Bank(NamedTuple):
    slow:np.ndarray
    bank:np.ndarray


def init():
    return Bank(np.zeros(64,np.float32),np.zeros((64,96),np.float32))


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-50.,50.)))


def positive(x):
    return np.logaddexp(np.float32(0),x)


def project(p,q,x):
    return x@p[q+".weight"].T+p[q+".bias"]


def listen(p,x):
    assert x.shape==(14,10) and x.dtype==np.uint8 and x.max()<=29
    hidden=p["listener.letters.weight"][x+p["listener.places"]]
    vec=(hidden*(x>0)[:,:,None]).sum(1)*.5
    choice=(vec@p['preference.weight'].T).ravel()
    choice[x[:,0]==0]=-1.e4
    choice=np.exp(choice-choice.max())
    choice/=choice.sum()
    selected=positive(project(p,'subject',choice@vec))
    selected/=np.maximum(1.e-6,np.linalg.norm(selected))
    vec=vec*(1.-choice[:,None])
    band=np.pad(vec,((1,1),(0,0)))
    vec=project(p,"listener.local",np.concatenate([band[:-2],vec,band[2:]],1))
    feature=vec*sigmoid(vec)
    logits=feature@p["listener.meter.weight"].T
    logits[x[:,0]==0]=-1e4
    weights=np.exp(logits-logits.max(0))
    weights/=weights.sum(0)
    glyphs=p["listener.identity"][x[:,:3]].reshape(14,96)
    return (weights[:,2:].T@feature).ravel(),weights[:,:2].T@glyphs,selected


def step(p,s,x,form):
    assert form in ("PD4","GP4")
    text,value,selected=listen(p,x)
    current=np.zeros(96,np.float32)
    h,b=s
    for _ in range(4):
        inputs=np.concatenate((text,current))
        if form=="PD4":
            top,base,clock=np.split(positive(project(p,"cell.stimulus",inputs)+project(p,"cell.loop",h)),3)
            total=top+base+1.e-5
            h=h+(1.-np.exp(-clock*total))*((top-base)/total-h)
        else:
            r,z,n=np.split(inputs@p["cell.weight_ih"].T+p["cell.bias_ih"],3)
            a,d,c=np.split(h@p["cell.weight_hh"].T+p["cell.bias_hh"],3)
            gate=sigmoid(z+d)
            h=gate*h+(1.-gate)*np.tanh(n+sigmoid(r+a)*c)
        field=project(p,"address",np.concatenate([text,h]))
        terms=positive(field[:192].reshape(3,8,8).sum(-1)/np.float32(8**.5))
        terms/=np.maximum(1.e-6,np.linalg.norm(terms,axis=1,keepdims=True))
        slots=(selected[None,:,None]*terms[:,None,:]).reshape(3,64)
        current=slots[-1]@b
    gates=sigmoid(field[-2:,None])*.99
    b=b+slots[:2].T@(gates*(value-slots[:2]@b))
    return Bank(h,b),12.*current.reshape(3,32)[:,:26]
