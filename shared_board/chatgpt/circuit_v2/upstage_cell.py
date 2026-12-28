"""UPSTAGE. One projection of the writer's own voltages and one fading value per history."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
ARMS=("off","carry","turned","immediate")
SIZE=12*640


def measure(state):
    body=state[0]
    assert body.ndim==2 and body.size(1)==28357
    v=body[:,:2*SIZE].reshape(len(body),12,2,640)[:,:,0].flatten(1)
    assert v.isfinite().all()and v.abs().amax()<=1.0001
    return v


def fit(near,far):
    assert near.shape==far.shape==(48,SIZE)
    d=(near-far).mean(0)
    b=(d*far.mean(0)).sum()
    assert b.isfinite()and d.isfinite().all()and d.square().sum()>1.e-7
    return d,b


def level(v,axis):
    d,b=axis
    return (((v*d).sum(1)-b)/d.square().sum()).clamp(0.,1.)


def advance(state,past,axis,arm):
    assert arm in ARMS
    v=measure(state)
    r=level(v,axis)
    assert r.shape==past.shape and 0<=past.min()and past.max()<=1.
    a=torch.maximum(r,.95*past)
    w=(r*0. if arm=="off"else 1.-r if arm=="immediate"else a-r)
    assert a.isfinite().all()and w.min()>=0 and w.max()<=1.
    d=axis[0]
    if arm=="turned":d=d.view(12,640).roll(307,1).flatten()
    raw=v+w[:,None]*d
    now=raw.clamp(-1.,1.)
    now=torch.where(w[:,None]>0,now,v)
    body=state[0].clone()
    layers=body[:,:2*SIZE].view(len(body),12,2,640)
    layers[:,:,0]=now.view(len(v),12,640)
    after=(body,*state[1:])
    assert torch.equal(body[:,2*SIZE:],state[0][:,2*SIZE:])
    assert torch.equal(layers[:,:,1],state[0][:,:2*SIZE].view(len(body),12,2,640)[:,:,1])
    assert torch.equal(measure(after),now)
    metrics=torch.stack((r,a,w,(now-v).square().sum(1).sqrt(),(raw.abs()>1.).sum(1)),1)
    return after,a,metrics
