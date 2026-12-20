"""Fit the 32-row printed region with fixed language trajectories and no teacher features."""
from pathlib import Path
from hashlib import sha256
import sys
import math
import io
import time
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,digest,signature,atomic
from doorway_train import digest_array
from dovetail_sense import runner,stimuli,targets,LOCK,GROUP,sources
from dovetail_cases import verify_deck,deck,SALT,BODIES,VARIANTS
from dovetail_cell import (Contacts,KEYS,VAL,C,WIDTH,FEATURE,SITES,N,A,THRESHOLD,
                          SETTLE,GAIN,BIAS,intent,finished)

BATCH=24
RATE=.003
L2=.002
STEPS=2048
RECORD=(1,100,101,110,STEPS)


def ordering(seed,n=3072,count=STEPS):
    assert n%BATCH==0
    rng=torch.Generator().manual_seed(SALT+313*seed)
    return torch.cat([torch.randperm(n,generator=rng)
                      for _ in range(math.ceil(count*BATCH/n))])[:count*BATCH].view(count,BATCH)


def initial(mode,seed):
    torch.manual_seed(SALT+811*seed)
    return Contacts(mode)


def optimizer(net):
    return torch.optim.AdamW(net.parameters(),lr=RATE,weight_decay=L2,foreach=False)


def vector(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach().contiguous()


def setup(f,i,proof,n):
    return dict(family=f,seed=i,origin=proof,code={**sources(),"dovetail_train":digest(Path(__file__))},
          lock=LOCK,schedule=SALT+i*313,start=SALT+811*i,steps=STEPS,lr=RATE,decay=L2,
          batch=BATCH,group=GROUP,norm=1.,cycles=SETTLE,words=SITES,width=WIDTH,
          keys=KEYS,values=VAL,scale=GAIN,bias=BIAS,threshold=THRESHOLD,alphabet=A,
          max_letters=N-1,old_state=n,added=KEYS*VAL,extra=vector(initial("both",i)).numel(),
          course=verify_deck()["course"],engine=str(torch.__version__))


def sample(net,x,yy,truth):
    n=x.size(0)
    links=net.initial(n)
    drives=[]
    valid=[]
    for frame in x.unbind(1):
        s,text,links=net(frame,links)
        drives.append(s)
        valid.append(frame[...,2*C:2*C+A].sum((1,2))>0)
    which=torch.stack(drives,1)
    valid=torch.stack(valid,1)
    target=torch.full(valid.shape,2,dtype=torch.long)
    target[:,-1]=yy
    ask=yy>=3
    category=F.cross_entropy(which[valid],target[valid])
    score=F.cross_entropy(text.flatten(0,1),truth.flatten(),reduction="none").view(n,N)
    spelling=(score.mean(1)*ask).sum()/ask.sum().clamp_min(1)
    with torch.no_grad():
        action,choice,level=intent(which)
        reply,end=finished(text.argmax(-1))
        right=int(((action==target)&(level>=THRESHOLD)&valid).sum())
        wrong=int(((target==2)&(action!=2)&valid).sum())
        letters=int(((truth==reply).all(-1)&end&ask).sum())
        counts=dict(actions=int(valid.sum()),right=right,wrong=wrong,queries=int(ask.sum()),whole=letters)
    return category,spelling,counts


def update(model,opt,x,y,gold,step,ix):
    opt.zero_grad(set_to_none=True)
    a,b,counts=sample(model,x[ix],y[ix],gold[ix])
    loss=a+b
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(step=step,action=float(a.detach()),letters=float(b.detach()),gradient=float(g),
                loss=float(loss.detach()),**counts)


def save_tensor(path,v):
    obj=io.BytesIO()
    torch.save(v,obj)
    bits=obj.getvalue()
    if path.exists():
        restored=torch.load(path,map_location="cpu",weights_only=True)
        assert restored["stamp"]==v["stamp"] and restored["step"]==v["step"]
        assert all(torch.equal(z,restored["weights"][k]) for k,z in v["weights"].items())
    else:
        atomic(path,lambda p:p.write_bytes(bits))


def train(dest,mode,i,x,truth,meta,indices,stop=STEPS):
    folder=dest/mode
    folder.mkdir(exist_ok=True)
    tag=signature(dict(settings=meta,mode=mode))
    summary=folder/"result.json"
    if summary.exists():
        t=json.loads(summary.read_bytes())
        assert t["stamp"]==tag and t["last"]==stop
        assert digest(folder/"final.pt")==t["file"]
        return
    model=initial(mode,i)
    opt=optimizer(model)
    y,gold=truth
    ref=digest_array(vector(model))
    resume=folder/"first.pt"
    start=time.monotonic()
    records=[]
    if not resume.exists():
        for j in range(100):
            records.append(update(model,opt,x,y,gold,j+1,indices[j]))
        save_tensor(resume,dict(stamp=tag,step=100,weights=model.state_dict(),opt=opt.state_dict(),
                               records=records,rng=torch.get_rng_state()))
    def restart():
        v=torch.load(resume,map_location="cpu",weights_only=True)
        assert v["stamp"]==tag and v["step"]==100 and len(v["records"])==100
        actor=initial(mode,i)
        actor.load_state_dict(v["weights"])
        solver=optimizer(actor)
        solver.load_state_dict(v["opt"])
        torch.set_rng_state(v["rng"])
        return actor,solver,v["records"]
    if not records:
        model,opt,records=restart()
    # Compare an uninterrupted continuation and a separate restore for ten steps.
    control=[]
    for j in range(100,110):
        values=update(model,opt,x,y,gold,j+1,indices[j])
        control.append((values,digest_array(vector(model))))
    model,opt,records=restart()
    for j in range(100,stop):
        log=update(model,opt,x,y,gold,j+1,indices[j])
        if j<110:
            assert (log,digest_array(vector(model)))==control[j-100]
        records.append(log)
        if j in (109,511,1023,1535,2047):
            print(mode,i,j+1,round(log["loss"],4),round(time.monotonic()-start,1),flush=True)
    assert len(records)==stop
    final=folder/"final.pt"
    save_tensor(final,dict(stamp=tag,step=stop,weights=model.state_dict(),opt=opt.state_dict(),
                         rng=torch.get_rng_state()))
    for chunk in range(0,stop,256):
        p=folder/("steps"+str(chunk//256)+".json")
        block=records[chunk:chunk+256]
        if p.exists():
            assert json.loads(p.read_bytes())==block
        else:
            store(p,block)
    store(summary,dict(mode=mode,stamp=tag,start=ref,last=stop,weights=digest_array(vector(model)),
           first=digest(resume),file=digest(final),seconds=time.monotonic()-start,ten=signature(control),
           history=signature(records),schedule=digest_array(indices),through=110))


def restore(folder,mode,seed,fingerprint):
    ref=folder/mode
    doc=json.loads((ref/"result.json").read_bytes())
    path=ref/"final.pt"
    assert doc["stamp"]==signature(dict(settings=fingerprint,mode=mode))
    assert digest(path)==doc["file"] and doc["last"]==STEPS
    net=initial(mode,seed)
    assert digest_array(vector(net))==doc["start"]
    v=torch.load(path,map_location="cpu",weights_only=True)
    net.load_state_dict(v["weights"])
    assert v["stamp"]==doc["stamp"] and digest_array(vector(net))==doc["weights"]
    return net.eval().requires_grad_(False),doc


def directory(root,f,i):
    return root/("v2dovetail"+f+str(i))


def fit(root,f,i):
    folder=directory(root,f,i)
    folder.mkdir(exist_ok=True)
    reader,bank,identity=runner(root,f,i)
    n=sum(s.numel() for field in reader.net.initial(1) for s in field)
    config=setup(f,i,identity,n)
    path=folder/"settings.json"
    if path.exists():
        assert config==json.loads(path.read_bytes())
    else:
        store(path,config)
    if all((folder/u/"result.json").is_file() for u in VARIANTS):
        return
    items=deck("course")
    start=time.monotonic()
    x,light=stimuli(reader,bank,"course",items)
    duration=time.monotonic()-start
    trace=folder/"practice.json"
    if trace.exists():
        assert json.loads(trace.read_bytes())["light"]==light
    else:
        store(trace,dict(header=signature(config),light=light,seconds=duration))
    print(f,i,"stimuli",light["n"],round(duration,1),flush=True)
    truth=targets(items)
    indices=ordering(i)
    for mode in VARIANTS:
        train(folder,mode,i,x,truth,signature(config),indices)
    assert digest_array(x)==light["data"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=BODIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    fit(a.root,a.family,a.seed)
