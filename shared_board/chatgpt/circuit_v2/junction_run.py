"""JUNCTION. Controlled changes to the final contact of a genuine correction."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time
import math
import random

import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parcel_world as w
from parcel_cell import State,charge
from diode_train import base
from diode_world import TRAIN,UNSEEN
from stay_run import ask
from parcel_train import setup

SEED=552906
FORMS=("",*TRAIN[0],*UNSEEN[0])
TESTS=("original","object","context","values","keys","gains","all")


def deck(n=128):
    rng=random.Random(SEED)
    batch=[]
    for _ in range(n):
        who=rng.sample(w.HELD,8)
        x,y=rng.sample(w.OBJECTS[2:6],2)
        old=[]
        query=[]
        for j,obj in enumerate((x,y)):
            args=(*who[3*j:3*j+3],obj,obj)
            old.extend(w.paint(rng.choice(block),*args) for block in (w.TRANSFER,w.KEPT))
            query.extend(w.paint(rng.choice(q),*args) for q in w.Q)
        rng.shuffle(old)
        patch=w.paint(rng.choice(w.TRANSFER),who[6],who[7],who[2],x,x)
        inputs=np.stack([w.optical(t) for t in old+query+[prefix+patch for prefix in FORMS]])
        batch.append((inputs,w.answers(who),np.array(w.letter_codes(x),dtype=np.uint8)))
    return tuple(torch.from_numpy(np.stack(t)) for t in zip(*batch))


def signals(net,x,object_codes):
    stim,val,attention=net.listen(x[:,None])
    match=(x==object_codes[:,None]).all(-1)
    assert (match.sum(-1)==1).all()
    rank=attention[:,0].argmax(-1)
    observed=int(match[torch.arange(len(match)),rank].sum())
    return stim[:,0,:128],stim[:,0,128:],val[:,0],observed


def contacts(net,s,context,object_key):
    read=s.bank.new_zeros((len(context),96))
    h=s.slow
    for _ in range(4):
        h=net.cell(torch.cat((context,read),1),h)
        ctrl=net.address(torch.cat((context,h),1))
        a=ctrl[:,:192].reshape(-1,3,8,8).sum(-1)/math.sqrt(8)
        roles=F.normalize(F.softplus(a),dim=-1,eps=1e-6)
        slots=(object_key[:,None,:,None]*roles[:,:,None,:]).flatten(-2)
        read=torch.bmm(slots[:,2:],s.bank).squeeze(1)
    gains=.99*torch.sigmoid(ctrl[:,192:]).unsqueeze(-1)
    return h,slots[:,:2],gains


def study(net,inputs):
    x,y,obj=inputs
    seq=x[:,4:10]
    s,_=net.advance(x[:,:4],net.start(len(x)))
    true=(ask(net,s,seq)==y[:,:6]).all(-1)
    clean=signals(net,x[:,10],obj)
    best=contacts(net,s,*clean[:2])
    alternate,_=net.advance(x[:,10:11],s)
    target=y[:,[6,7,2,3,4,5]]
    rows=[]
    for i in range(len(FORMS)):
        actual=signals(net,x[:,10+i],obj)
        sanity,_=net.advance(x[:,10+i:11+i],s)
        direct=contacts(net,s,*actual[:2])
        for part in TESTS:
            drift=0.
            h,keys,gates=direct
            if part=="context":
                h,keys,gates=contacts(net,s,clean[0],actual[1])
            if part=="object":
                h,keys,gates=contacts(net,s,actual[0],clean[1])
            if part=="keys":
                keys=best[1]
            if part=="gains":
                gates=best[2]
            if part=="all":
                h,keys,gates=best
            value=(clean if part in ("values","all") else actual)[2]
            b=charge(s.bank,keys,gates,value,True)
            changed=State(h,b,s.commits+1)
            result=ask(net,changed,seq)
            if part in ("original","all"):
                ref=sanity if part=="original" else alternate
                drift=max(float((a-v).abs().max()) for a,v in zip(changed,ref))
                assert drift<.00001 and torch.equal(result,ask(net,ref,seq))
            correct=(result==target).all(-1)
            rows.append(dict(prefix=i,kind="plain" if i==0 else ("familiar" if i<=6 else "new"),mode=part,
                         total=len(x),before=int(true.all(1).sum()),six=int((true&correct).all(1).sum()),
                         after=int(correct.all(1).sum()),changes=int(correct[:,:2].all(1).sum()),
                         chosen=actual[3],original=int(true[:,2:].sum()),lost=int((true[:,2:]&~correct[:,2:]).sum()),
                         mean_gates=float(gates.mean()),audit=drift,outcome=w.mark(result.numpy())))
    assert all(t["outcome"]==rows[0]["outcome"] for t in rows if t["mode"]=="all" or t["prefix"]==0)
    return rows


@torch.inference_mode()
def run(root,inputs,form,seed):
    setup(seed)
    net,origin=base(root,form,seed)
    start=time.monotonic()
    rows=study(net,inputs)
    home=root/("v2junction"+form.lower()+str(seed))
    home.mkdir()
    payload=dict(form=form,seed=seed,origin=origin,program=sha256(Path(__file__).read_bytes()).hexdigest(),
                 deck=SEED,inputs=w.mark(inputs[0].numpy()),gold=w.mark(inputs[1].numpy()),
                 terms=w.mark(inputs[2].numpy()),seconds=time.monotonic()-start,rows=rows)
    with (home/"check.json").open("x") as fp:
        json.dump(payload,fp,allow_nan=False)
    print(form,seed,[r["six"] for r in rows if r["mode"]=="original"],
          [sum(t["six"] for t in rows if t["kind"]=="new" and t["mode"]==m) for m in TESTS],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    x=deck()
    for j in (1,2,3):
        for f in ("PD4","GP4"):
            run(a.root,x,f,j)
