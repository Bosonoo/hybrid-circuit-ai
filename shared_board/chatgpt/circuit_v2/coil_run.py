"""Registered factor exchanges and disturbance to a six-person state. No fit."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
import time
import math

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
import parcel_world as w
from parcel_route import Routed
from parcel_cell import Parcel
from parcel_train import setup


def cases():
    rng=random.Random(921337)
    episodes=[]
    for i in range(128):
        names=rng.sample(w.HELD,8)
        things=rng.sample(w.OBJECTS[2:6],2)
        events=[]
        prompts=[]
        for j,object_ in enumerate(things):
            args=(*names[3*j:3*j+3],object_,object_)
            events.extend([w.paint(rng.choice(a),*args) for a in (w.TRANSFER,w.KEPT)])
            prompts.extend(w.paint(rng.choice(a),*args) for a in w.Q)
        rng.shuffle(events)
        new=w.paint(rng.choice(w.TRANSFER),names[6],names[7],names[2],things[0],things[0])
        follow=[rng.choice(prefix)+new for prefix in [w.REAL,w.DENY,w.WAIT]]
        episodes.append(([w.optical(line) for line in events+prompts+follow],w.answers(names)))
    x,y=map(np.stack,zip(*episodes))
    return torch.from_numpy(x),torch.from_numpy(y)


def queries(m,s,words):
    b,t=words.shape[:2]
    state=type(s)(*(v.repeat_interleave(t,0) for v in s))
    p=words.flatten(0,1).unsqueeze(1)
    _,net=m.advance(p,state)
    logits=net.reshape(b,t,3,26)
    if isinstance(m,Routed):
        z=m.listen(p)[0][:,0]
        x=z[:,:128]
        a=z[:,128:]
    else:
        x=m.listener(p)[0][:,0]
    h=state.slow
    r=x.new_zeros((b*t,96))
    for _ in range(4):
        h=m.cell(torch.cat([x,r],-1),h)
        c=m.address(torch.cat([x,h],-1))[:,128:192]
        if isinstance(m,Routed):
            d=F.normalize(F.softplus(c.reshape(-1,8,8).sum(-1)/math.sqrt(8)),dim=-1,eps=1e-6)
        else:
            z=F.softplus(c.reshape(-1,2,8,4).sum(-1)*.5)
            a,d=F.normalize(z,dim=-1,eps=1e-6).unbind(1)
        key=(a[:,:,None]*d[:,None,:]).flatten(1)
        r=torch.bmm(key[:,None,:],state.bank).squeeze(1)
    calc=12.*r.reshape(b,t,3,32)[...,:26]
    drift=float((calc-logits).abs().max())
    assert drift<.001 and torch.equal(calc.argmax(-1),logits.argmax(-1)),drift
    return logits.argmax(-1),a.reshape(b,t,8),d.reshape(b,t,8),drift


def score_bank(bank,a,b):
    key=(a[...,None]*b[:,:,None,:]).flatten(-2)
    raw=torch.bmm(key,bank)
    return raw.reshape(len(a),-1,3,32)[...,:26].argmax(-1)


def identities(pred,gold):
    return (pred==gold).all(-1)


def exchange(s,a,b,normal,people):
    i=torch.arange(6).repeat_interleave(2)
    l=(i+3)%6
    m=i//3*3+(i+torch.arange(1,3).repeat(6))%3
    j=(m+3)%6
    assert torch.all(i!=j) and torch.all(m!=i) and torch.all(m!=j)
    r=score_bank(s.bank,a[:,j],b[:,i])
    c=score_bank(s.bank,a[:,i],b[:,j])
    assert torch.equal(score_bank(s.bank,a[:,j],b[:,j]),normal[:,j])
    valid=identities(normal,people)
    correct=valid[:,i]&valid[:,j]&valid[:,l]&valid[:,m]
    rows=[]
    for change,output,true,other in (("first",r,l,m),("second",c,m,l)):
        ok=identities(output,people[:,true])
        reverse=identities(output,people[:,other])
        rows.append(dict(change=change,n=ok.numel(),intact=int(valid[:,i].sum()),whole=int(valid[:,j].sum()),
                         right=int(ok.sum()),converse=int(reverse.sum()),stayed=int(identities(output,people[:,i]).sum()),
                         switched=int(identities(output,people[:,j]).sum()),both_correct=int((ok&correct).sum()),
                         conditioned=int(correct.sum()),from_left=int(ok[:,:6].sum()),from_right=int(ok[:,6:].sum())))
    return rows


def overlaps(a,b):
    src=torch.arange(6)
    noun=src//3*3+(src+1)%3
    role=(src+3)%6
    unrelated=(noun+3)%6
    def sim(x,ix):
        return float((x*x[:,ix]).sum(-1).mean())
    k=(a[...,None]*b[:,:,None,:]).flatten(-2)
    return [dict(factor=term,same_object=sim(x,noun),same_role=sim(x,role),different=sim(x,unrelated))
            for term,x in zip(["first","second","outer"],[a,b,k])]


def changes(m,x,y,s,pred):
    rows=[]
    for j,tag in enumerate(("correct","deny","imagine")):
        after,_=m.advance(x[:,10+j:11+j],s)
        now,_,_,drift=queries(m,after,x[:,4:10])
        gold=y[:,:6].clone()
        if j==0:
            gold[:,:2]=y[:,6:]
        ok=identities(now,gold)
        kept=identities(pred[:,2:],y[:,2:6])
        diff=(after.bank-s.bank).flatten(1)
        n=diff.norm(dim=1)/s.bank.flatten(1).norm(dim=1).clamp_min(1.e-8)
        rows.append(dict(event=tag,histories=len(y),before=int(identities(pred,y[:,:6]).all(1).sum()),
                         all_six=int(ok.all(-1).sum()),changed_roles=int(ok[:,:2].all(-1).sum()),
                         bystanders=int(kept.sum()),lost=int((kept&(~ok[:,2:])).sum()),
                         false_accept=int(identities(now[:,:2],y[:,6:]).all(-1).sum()) if j else 0,
                         unchanged=int((diff==0).all(-1).sum()),max_change=float(diff.abs().max()),
                         mean_relative=float(n.mean()),peak_relative=float(n.max()),audit=drift))
    return rows


@torch.no_grad()
def run(root,kind,form,seed):
    setup(seed)
    base=root/(("v2parcel"+form.lower()+str(seed)) if kind=="original" else
               ("v2routetied"+form.lower()+str(seed)*2))
    model=(Parcel if kind=="original" else Routed)(form)
    disk=base/"u2400.pt"
    proof=json.loads((root/("v2route"+kind+form.lower()+str(seed)*2)/"results.json").read_bytes())
    assert hashlib.sha256(disk.read_bytes()).hexdigest()==proof["checkpoint"]
    model.load_state_dict(torch.load(disk,weights_only=True,map_location="cpu")["net"])
    model.eval()
    start=time.perf_counter()
    x,y=cases()
    s,_=model.advance(x[:,:4],model.start(len(x)))
    pred,a,b,drift=queries(model,s,x[:,4:10])
    data=dict(kind=kind,form=form,seed=seed,source=proof["checkpoint"],deck=w.mark(x.numpy()),gold=w.mark(y.numpy()),
              drift=drift,answers=int(identities(pred,y[:,:6]).sum()),complete=int(identities(pred,y[:,:6]).all(1).sum()),
              overlap=overlaps(a,b),changes=changes(model,x,y,s,pred),hybrids=exchange(s,a,b,pred,y[:,:6]))
    data["seconds"]=time.perf_counter()-start
    folder=root/("v2coiltest"+kind+form.lower()+str(seed))
    folder.mkdir()
    with (folder/"check.json").open("x") as f:
        json.dump(data,f,allow_nan=False)
    print(kind,form,seed,data["complete"],[(r["right"],r["converse"]) for r in data["hybrids"]],
          [(r["all_six"],r["lost"],r["unchanged"]) for r in data["changes"]],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    for seed in (1,2,3):
        for variant in ("original","tied"):
            for form in ("PD4","GP4"):
                run(args.root,variant,form,seed)
