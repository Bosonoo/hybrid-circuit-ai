"""R3SAMPLER. Forecast the risk of a large change in each visible signal."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sample_cell import (create,load,OUT,HOME,STATE,TAGS,reply_ids,fingerprint,checksum,
                         numeric,store,pair,fork,sensors,latent,FORCE,LOOKS,CERTAINTY,
                         TOLERANCE,get as prior,read as previous)
from sample_world import make_case,gallery,N,STYLES
from sample_exam import compact
from find_exam import reach

CODE="R3SAMPLER"
SALTS=(615187,469571)
FITS=("future","now","shuffled")
ARMS=(*FITS,"confidence","one","two","three","six","blind","mean")
LIMIT=.05


def event(x,y):
    return ((x-y).abs()>TOLERANCE).float()


def read(net,st,reply,method):
    if method=="mean":
        return previous(net,st,reply,"future")
    x=sensors(net,st,reply)
    if method=="blind":
        x=x.clone()
        x[:,10:]=0.
    out=net.decision(x).sigmoid()
    probability=out[:,4:]
    risk=probability.amax(1)
    confidence,chosen=out[:,:4].max(1)
    chosen=torch.where(st.permission>.5,chosen,torch.zeros_like(chosen))
    return chosen,confidence,risk,probability,latent(x)


def stop(confidence,risk,step,method):
    if step>=LOOKS:
        return torch.ones_like(confidence,dtype=torch.bool)
    if method in FORCE:
        return torch.full_like(confidence,step>=FORCE[method],dtype=torch.bool)
    ready=confidence>=CERTAINTY
    if method in ("now","confidence"):
        return ready
    return ready&(risk<=(TOLERANCE if method=="mean" else LIMIT))


def get(tag,method):
    if method=="mean":
        return prior(tag,"future")
    fit=method if method in FITS else "future"
    net=create(tag)
    ck=tag+"_"+fit
    net.decision.load_state_dict(torch.load(HOME/CODE/(ck+".pt"),map_location="cpu",weights_only=True))
    assert checksum(net)==load(OUT/CODE/(ck+"_fit.json"))["model"]
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def look(net,st,frame,method="future"):
    assert len(frame)==1
    active=net.orient(st,frame,"forward")
    for step in range(1,LOOKS+1):
        active,_,_,_,_=net.glance(active,frame)
        action,prob,risk,_,_=read(net,active,torch.tensor([-1]),method)
        if stop(prob,risk,step,method).item():
            return active,action,step
    raise AssertionError("glance limit")
