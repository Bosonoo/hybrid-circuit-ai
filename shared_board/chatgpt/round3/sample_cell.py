"""R3SAMPLE. Let the current voltages predict what further looks will show."""
from pathlib import Path
import sys
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from nearby_cell import (Relative,TAGS,OUT,HOME,STATE,LOOKS,COAST,checksum,store,load,
                         numeric,fingerprint,fork,pair,prepare)
from find_cell import evidence,reply_ids,Unit,embed,steer,apply
from sample_world import CODE

FITS=("future","now","shuffled")
ARMS=("future","now","shuffled","confidence","one","two","three","six","blind")
FORCE={"one":1,"two":2,"three":3,"six":6}
CERTAINTY=.90
TOLERANCE=.30


def head(family):
    size=39 if family=="C" else 18
    body=nn.Sequential(Unit(family,12,size),nn.Linear(size,8))
    assert sum(p.numel() for p in body.parameters())==1880
    return body


def create(tag):
    net=prepare(tag)
    net.decision=head(tag[0])
    return net


def measurements(net,st):
    raw=st.best[:,[0,4]]
    unseen=st.tired[:,:,1].masked_fill(st.tired[:,:,0]>.25,-1.)
    primary,index=unseen.max(1)
    mask=(net.points[None]-net.points[index,None]).abs().amax(-1)<=2
    secondary=unseen.masked_fill(mask,-1.).max(-1).values
    levels=torch.cat((raw,primary[:,None],secondary[:,None]),1)
    return ((levels-.9)*10.).clamp(-1.,1.)


def sensors(net,st,reply):
    return torch.cat((evidence(st,reply),measurements(net,st)),1)


def latent(values):
    # Two signed match signals plus two normalized similarities.
    return values[:,[0,1,8,9]]


def read(net,st,reply,method):
    x=sensors(net,st,reply)
    if method=="blind":
        x=x.clone()
        x[:,10:]=0.
    out=net.decision(x)
    forecast=out[:,4:].tanh()
    cost=(forecast-latent(x)).abs().amax(1)
    certainty,chosen=out[:,:4].sigmoid().max(-1)
    chosen=torch.where(st.permission>.5,chosen,torch.zeros_like(chosen))
    return chosen,certainty,cost,forecast,latent(x)


def stop(confidence,change,step,method):
    if step>=LOOKS:
        return torch.ones_like(confidence,dtype=torch.bool)
    if method in FORCE:
        return torch.full_like(confidence,step>=FORCE[method],dtype=torch.bool)
    ready=confidence>=CERTAINTY
    if method in ("now","confidence"):
        return ready
    return ready&(change<=TOLERANCE)


def get(tag,method):
    fit=method if method in FITS else "future"
    net=create(tag)
    ck=tag+"_"+fit
    net.decision.load_state_dict(torch.load(HOME/CODE/(ck+".pt"),map_location="cpu",weights_only=True))
    assert checksum(net)==load(OUT/CODE/(ck+"_fit.json"))["model"]
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def look(net,st,frame,method="future"):
    # Single-observer implementation. The prediction receives no pixels
    # from the future. The only external clock is the six-glance budget.
    assert len(frame)==1
    active=net.orient(st,frame,"forward")
    for step in range(1,LOOKS+1):
        active,_,_,_,_=net.glance(active,frame)
        action,prob,change,_,_=read(net,active,torch.tensor([-1]),method)
        if stop(prob,change,step,method).item():
            return active,action,step
    raise AssertionError("glance limit")
