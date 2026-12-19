"""Use practice branches to supervise one extra conductance in a frozen cell."""
import argparse
from pathlib import Path
import json
from hashlib import sha256
import sys
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parcel_train import setup
from parcel_world import mark
from parcel_cell import State
from parcel_route import Routed
from diode_cell import Contact,Protected,words
from diode_world import TASKS,lessons

TYPES=("label","future","shuffled")
STEPS=1200
BATCH=128


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def base(root,form,seed):
    d=root/("v2routetied"+form.lower()+str(seed)*2)
    origin=json.loads((d/"results.json").read_bytes())["checkpoint"]
    assert digest(d/"u2400.pt")==origin
    data=torch.load(d/"u2400.pt",weights_only=True,map_location="cpu")
    assert data["through"]==2400 and data["config"]["seed"]==seed and data["config"]["form"]==form
    net=Routed(form)
    net.load_state_dict(data["net"])
    net.eval().requires_grad_(False)
    return net,origin


def mounted(net,contact,form):
    m=Protected(form)
    cp=net.state_dict()
    m.load_state_dict({**cp,**{"contact."+k:v for k,v in contact.items()}},strict=True)
    m.eval().requires_grad_(False)
    return m


def feedback(net,st,ask,truth):
    n=len(ask)
    queries=ask.flatten(0,1).unsqueeze(1)
    repeat=State(*(v.repeat_interleave(3,dim=0) for v in st))
    _,z=net.advance(queries,repeat)
    x=z.log_softmax(-1).gather(-1,truth.long().reshape(-1,3,1))
    return x.reshape(n,-1).sum(-1)


@torch.no_grad()
def futures(net,x,y):
    s,_=net.advance(x[:,:4],net.start(len(x)))
    def force(layer,inputs,result):
        # Training only. Address and spelling come from the same live state.
        # .99 * sigmoid(log(10)) = .9. Applies at the final joint update.
        return torch.cat((result[:,:192],torch.full_like(result[:,192:],math.log(10.))),dim=-1)
    hook=net.address.register_forward_hook(force)
    try:
        yes,_=net.advance(x[:,4:5],s)
    finally:
        hook.remove()
    no=State(yes.slow,s.bank,s.commits)
    return feedback(net,yes,x[:,5:],y)-feedback(net,no,x[:,5:],y)


def fit(root,form,seed,school):
    setup(seed)
    net,origin=base(root,form,seed)
    started=time.monotonic()
    x,y,tasks=school
    nums=len(x)
    assert nums==12288 and x.shape[1:]==(8,14,10)
    grade=torch.cat([futures(net,x[j:j+BATCH],y[j:j+BATCH]) for j in range(0,nums,BATCH)])
    assert torch.isfinite(grade).all()
    shown=x[:,4]
    features=torch.cat([words(net,b) for b in shown.split(512)])
    present=shown[...,0]>0
    oracle=(tasks<3)
    trial=grade>0
    r=torch.Generator().manual_seed(400517+seed)
    perm=torch.randperm(nums,generator=r)
    negative=trial[perm]
    labels=torch.stack((oracle,trial,negative)).float()
    deck=torch.randint(nums,(STEPS,BATCH),generator=r)
    cfg=dict(seed=seed,form=form,origin=origin,n=nums,rate=.003,clip=1.,steps=STEPS,batch=BATCH,
             source=mark(x.numpy()),replies=mark(y.numpy()),truth=mark(oracle.numpy()),
             confidence=mark(grade.numpy()),selection=mark(deck.numpy()),permutation=mark(perm.numpy()),
             train=digest(Path(__file__)),cell=digest(Path(__file__).with_name("diode_cell.py")),
             world=digest(Path(__file__).with_name("diode_world.py")),causal_seconds=time.monotonic()-started)
    d=root/("v2diodeschool"+form.lower()+str(seed))
    d.mkdir()
    evidence=[]
    for i,tag in enumerate(TASKS):
        q=tasks==i
        for name,target in zip(TYPES,labels):
            evidence.append(dict(mode=name,tag=tag,n=int(q.sum()),admit=int(target[q].sum()),
                                 agree=int((target[q].bool()==oracle[q]).sum()),ties=int((grade[q]==0).sum()),
                                 mean=float(grade[q].mean()),least=float(grade[q].min()),most=float(grade[q].max())))
    with (d/"settings.json").open("x") as fp:
        json.dump(dict(**cfg,pairs=evidence),fp,allow_nan=False)
    for name,target in zip(TYPES,labels):
        begin=time.monotonic()
        torch.manual_seed(90531+seed)
        gate=Contact()
        count=sum(v.numel() for v in gate.parameters())
        stamp=mark(torch.cat([a.detach().flatten() for a in gate.parameters()]).numpy())
        opt=torch.optim.Adam(gate.parameters(),lr=.003)
        records=[]
        for step,inds in enumerate(deck,1):
            logits=gate(features[inds],present[inds])
            loss=F.binary_cross_entropy_with_logits(logits,target[inds])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step in (1,50) or not step%100:
                with torch.no_grad():
                    guess=torch.cat([gate(features[s],present[s]) for s in torch.arange(nums).split(512)])>0
                records.append(dict(step=step,loss=loss.item(),norm=float(norm),
                              fit=int((guess==target.bool()).sum()),correct=int((guess==oracle).sum()),
                              false_allow=int((~oracle&guess).sum()),false_stop=int((oracle&~guess).sum())))
        file=d/(name+".pt")
        with file.open("xb") as fp:
            torch.save(dict(gate=gate.state_dict(),config=cfg,mode=name,unit=count,step=STEPS,
                            optimizer=opt.state_dict(),rng=torch.random.get_rng_state()),fp)
        row=dict(mode=name,count=count,start=stamp,sha=digest(file),rows=records,seconds=time.monotonic()-begin)
        with (d/(name+".new")).open("x") as fp:
            json.dump(row,fp,allow_nan=False)
        (d/(name+".new")).rename(d/(name+".json"))
        print(seed,form,name,records[-1]["correct"],records[-1]["false_allow"],
              records[-1]["false_stop"],round(row["seconds"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",choices=(1,2,3),default=(1,2,3))
    a=p.parse_args()
    for k in a.seeds:
        setup(k)
        school=lessons(k)
        for f in ("PD4","GP4"):
            fit(a.root,f,k,school)
