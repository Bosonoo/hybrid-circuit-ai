"""F1. Only change existing language weights in the complete running model."""
import argparse
import math
import sys
import time
import hashlib
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Q,WORK,load_json,save_json
from train import setup,clock,put
from pulse import count
from project import Spoken,StudioStream
from polish import precise
from refer import Conversation

STEPS = 4800
TUNE = ("wires","pos","listen","focus","think","plastic","speak","emit","choice")


def start(name,c,device,base="W1R"):
    net,previous = precise(name,c,device,base)
    net.train()
    for k,p in net.named_parameters():
        p.requires_grad_(k.split(".")[0] in TUNE)
    return net,previous


def batch(ds,table,seed,j,h):
    data = ds.batch(seed,j)
    rng = np.random.default_rng([3125,seed,j])
    cutoff = np.array([.045]*6+[.018]*6+[.015]*9+[0.]*3,np.float32)
    mask = rng.random(data[:,:,:Q].shape,dtype=np.float32)<cutoff[:,None,None]
    h.update(data.tobytes())
    h.update(mask.tobytes())
    x = table[torch.as_tensor(data,device=table.device).long()]
    front = x[:,:,:Q,0]
    front.masked_fill_(torch.as_tensor(mask,device=table.device)&front.ne(0),1)
    return x


def loss(net,x):
    weights = net.physical()
    turn = net.practice(x[:,:,:Q],weights)[0]
    target = x[:,:,Q:].flatten(0,1)
    lp = net.logprob(turn,target,weights)
    return -(lp*target[...,0].ne(0)).sum()/target[...,0].ne(0).sum()


def fit(name,c,dataset,table,device,*,prefix="F1",steps=STEPS,make=start,objective=loss,rate=.00125):
    stem = f"{prefix}_{name}"
    if (WORK/f"{stem}.pt").exists():
        print(stem,"already exists")
        return
    net,previous = make(name,c,device)
    seed = int(name[1])
    meta = dict(name=name,started=clock(),updates=0,trainable=count(net),total=sum(p.numel() for p in net.parameters()),
                state=sum(t.numel() for t in net.start(1)),milestones=[],parent=previous["practice"])
    print(clock(),stem,flush=True)
    groups = {}
    for k,param in net.named_parameters():
        if param.requires_grad:
            mult = .03 if k.startswith("wires.") else .15 if k.startswith(("speak.","emit.","choice.")) else 1.
            if k.endswith((".pair",".logit_g",".rest")):
                mult *= 4.
            groups.setdefault(mult,[]).append(param)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],lr=rate,
                            weight_decay=.001,fused=device=="cuda")
    a = torch.zeros((),device=device)
    h = hashlib.blake2b(digest_size=12)
    t = time.perf_counter()
    for j in range(steps):
        step = rate*min((j+1)/160.,1.)*(.04+.48*(1.+math.cos(math.pi*j/steps)))
        for g in opt.param_groups:
            g["lr"] = g["scale"]*step
        opt.zero_grad(set_to_none=True)
        value = objective(net,batch(dataset,table,seed,j,h))
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        a += value.detach()
        if (j+1)%400==0:
            recent = a.item()/400.
            assert math.isfinite(recent)
            meta.update(ended=clock(),updates=j+1,practice=h.hexdigest(),elapsed=round(time.perf_counter()-t,3))
            meta["milestones"].append(dict(update=j+1,nll=round(recent,8)))
            a.zero_()
            if j+1==steps:
                put(net,stem,meta)
            save_json(WORK/f"{stem}_train.json",meta)
            print(clock(),stem,j+1,flush=True)


def validate(c,ds,table,device,base="W1R"):
    sizes = []
    x = batch(ds,table,1,221,hashlib.blake2b())
    assert x.shape[:3]==(24,24,32)
    for arm in "CG":
        net,previous = start(arm+"1",c,device,base)
        sizes.append([count(net),sum(p.numel() for p in net.parameters())])
        assert previous["state"]==sum(t.numel() for t in net.start(1)) and sizes[-1][1]==previous["total"]
        value = loss(net,x)
        value.backward()
        for k,p in net.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
            else:
                assert p.grad is None,k
        with torch.inference_mode():
            net.eval()
            agent = StudioStream(net,c)
            a = x[:2,:5,:Q]
            t = net.start(2)
            for q in a.unbind(1):
                out,_ = net.listen_once(q[:,None],t,None,agent.fixed,agent.command_fixed,agent.ink_fixed)
                t = out.state
            end = net.channels(a,agent.fixed)[0]
            tol = .007 if device=="cuda" else .0002
            torch.testing.assert_close(t.voltage,end.state.voltage,atol=tol,rtol=tol)
            assert sum(p.numel() for p in t)==2*previous["state"]
        print(arm,sizes[-1],"gradients, streaming and frozen state sizes checked")
    assert all(abs(p/q-1.)<.01 for p,q in zip(*sizes))
    if device=="cuda":
        print("Peak allocated MB",torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = Conversation(d,c)
    table = torch.tensor(c.points(),device=args.device)
    if args.runs[0]=="check":
        validate(c,ds,table,args.device,*args.runs[1:])
    else:
        for name in args.runs:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,c,ds,table,args.device)
