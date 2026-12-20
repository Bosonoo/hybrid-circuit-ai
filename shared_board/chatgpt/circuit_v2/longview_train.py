"""LONGVIEW calibration and resumed training. See longview_home.py for the local GPU runner."""
from contextlib import nullcontext
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from hashlib import sha256

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch.nn import functional as F
from book_train import arc,count,digest,detached,proof,setup,signature,store,atomic
from hinge_train import CODE,ANSWER,GOLD,EDGE,FACT,piece,parent,FILES
from longview_audit import ALPHABET,checked,BATCH,TICKS,STEPS
from longview_cases import identity as reserve
from longview_cell import Longview,VIEWS,WIDTH,TAU

ARMS=("onceballadlarge","barebriefbase","bareequalres")
SEED=936517


def sources():
    return {s:digest(Path(__file__).with_name(s+".py")) for s in (*FILES,"longview_cell","longview_cases",
          "longview_audit","longview_train","spindle_cases","refrain_cases")}


def checksum(net):
    h=sha256()
    for p in net.parameters():
        h.update(p.detach().cpu().numpy().astype("<f4",copy=False).tobytes())
    return h.hexdigest()


def purpose(logits,target):
    truth=target&CODE
    teacher=(target&ANSWER)>0
    word=(target&GOLD)>0
    short=(target&FACT)>0
    first=(target&EDGE)>0
    end=(truth==3)&teacher
    spoken=(truth>=8)|(truth==3)
    cost=F.cross_entropy(logits.flatten(0,1).float(),truth.flatten().long(),reduction="none")
    cost=cost.view_as(truth)
    # Each stream contributes equally. Retain owner language at .18.
    weight=spoken*torch.where(teacher,1.,.18)*(1.+5.*word+3.*short+first+2.*end)
    per_stream=weight.sum(1).clamp_min(1.)
    objective=((weight*cost).sum(1)/per_stream).mean()
    counts=[]
    for select in (teacher,word,short,end):
        counts.extend(((cost.detach()*select).sum(),select.sum()))
    return objective,torch.stack(counts)


def groups(net,large):
    return [dict(params=list(net.base.parameters()),peak=.00006 if large else .00015),
            dict(params=list(net.goal.parameters()),peak=.0003)]


def train(a,monitor=None):
    assert a.mode+a.family in ARMS and a.view in VIEWS
    assert a.seed in (1,2,3) and a.through==(STEPS if a.restart else 110)
    setup(a.device,SEED+a.seed)
    t0=time.monotonic()
    out=a.out
    data,info,lock=checked(a.data,a.seed)
    stream=torch.from_numpy(data.astype(np.int32)).to(a.device)
    del data
    on=a.device=="cuda"
    amp=lambda: torch.autocast("cuda",dtype=torch.bfloat16) if on else nullcontext()
    def clock():
        if on:
            torch.cuda.synchronize()
        return time.monotonic()-t0
    def record(label,**kw):
        item=dict(kind=label,step=step,since=clock(),**kw)
        with (out/"progress.jsonl").open("a",encoding="ascii") as f:
            f.write(json.dumps(item,allow_nan=False,sort_keys=True)+"\n")
        print(label,step,round(item["since"],3),flush=True)
    base=parent(a.family,a.seed,a.parent,a.origin,a.mode,on)
    net=Longview(base,a.view,on).to(a.device)
    step=0
    sample,_=piece(stream,1)
    check={}
    with torch.no_grad(),amp():
        expected,s0=net.base(sample)
        v,s=net(sample)
        assert torch.equal(v,expected) and torch.isfinite(v).all()
        for old,new in zip(s0,s[:-1],strict=True):
            assert all(torch.equal(x,y) for x,y in zip(old,new,strict=True))
        check.update(exact=True,symbols=v.shape[0]*v.shape[1],state=sum(z.numel() for b in s for z in b)//BATCH,
                     extra_state=sum(t.numel() for t in s[-1])//BATCH)
        assert check["extra_state"]==2*WIDTH+2
        del expected,s0,v,s
    params=groups(net,a.family=="balladlarge")
    cfg=dict(view=a.view,source=info["oracle"],tau=TAU,width=WIDTH,origin=a.origin,family=a.family,
             seed=a.seed,mode=a.mode,count=count(net),extra=count(net.goal),initial_goal=checksum(net.goal),
             data=info["data"],audit=lock,code=sources(),device=a.device,amp=on,alphabet=ALPHABET,initial=check,
             steps=STEPS,batch=BATCH,length=TICKS,lr=[p["peak"] for p in params],clip=1.,warm=160,
             algorithm="AdamW(.9,.95,.08)",torch=str(torch.__version__),condition=reserve(),
             peak_decay=net.goal.decay,course="orchard plus paired updates",salt=SEED)
    identity=signature(cfg)
    out.mkdir(parents=True,exist_ok=False)
    store(out/"settings.json",cfg)
    opt=torch.optim.AdamW(params,lr=0.,betas=(.9,.95),weight_decay=.08,fused=on)
    state=net.initial(BATCH)
    if a.restart:
        assert a.through==STEPS
        old=json.loads((a.restart/"settings.json").read_bytes())
        assert old==cfg
        rec=json.loads((a.restart/"proof.json").read_bytes())
        save=a.restart/"u000100.pt"
        table=[json.loads(b) for b in (a.restart/"progress.jsonl").read_bytes().splitlines()]
        item,=[r for r in table if r["kind"]=="checkpoint" and r["step"]==100]
        assert digest(save)==item["sha256"]
        bank=torch.load(save,weights_only=True,map_location="cpu")
        assert bank["hash"]==identity and bank["step"]==100
        net.load_state_dict(bank["model"])
        opt.load_state_dict(bank["opt"])
        torch.set_rng_state(bank["cpu"])
        if on:
            torch.cuda.set_rng_state(bank["gpu"])
        state=tuple(tuple(x.to(a.device) for x in entry) for entry in bank["live"])
        step=100
        del bank
    record("start",config=identity)
    losses=[]
    acts=[]
    stats=[]
    current=step
    seconds=0.
    first=step
    start=clock()
    while step<a.through:
        if monitor is not None:
            monitor(step)
        step+=1
        contact,targets=piece(stream,step)
        for group in opt.param_groups:
            group["lr"]=arc(step,STEPS,group["peak"],160)
        opt.zero_grad(set_to_none=True)
        with amp():
            logits,next_state=net(contact,state)
        loss,counts=purpose(logits,targets)
        loss.backward()
        mag=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if step in (1,2,10):
            grads={k:float(p.grad.norm()) for k,p in net.goal.named_parameters()}
            assert all(math.isfinite(x) for x in grads.values()) and grads["send.weight"]>0.
            if step==1:
                assert all(x==0. for k,x in grads.items() if k!="send.weight")
            if step>=2:
                assert min(grads.values())>0.
            record("port",gradients=grads)
        opt.step()
        state=detached(next_state)
        if 100<step<=110:
            losses.append(loss.detach())
            acts.append(logits.detach().argmax(-1))
        stats.append(torch.cat((torch.stack((loss.detach(),mag)),counts)))
        if step%64==0 or step in (1,100,110,512,1280,a.through):
            t=clock()-start
            seconds+=t
            a1=torch.stack(stats).cpu().numpy()
            assert np.isfinite(a1).all() and len(a1)==step-current
            counters=a1[:,2:].astype("float64").sum(0).reshape(4,2)
            record("train",seconds=t,rate=BATCH*TICKS*len(a1)/t,n=len(a1),
                   loss=float(a1[:,0].mean()),grad=float(a1[:,1].mean()),max_grad=float(a1[:,1].max()),
                   lr=[group["lr"] for group in opt.param_groups],costs=counters.tolist())
            current=step
            stats.clear()
            if step==110:
                evidence=proof(net,opt,state,acts,losses)
                if a.restart:
                    assert rec==evidence
                    record("restart",exact=True,n=evidence["n"],signature=signature(evidence))
                store(out/"proof.json",evidence)
                acts.clear()
                losses.clear()
            if step in (100,STEPS):
                save=out/f"u{step:06d}.pt"
                bank=dict(hash=identity,step=step,model=net.state_dict(),opt=opt.state_dict(),
                          live=state,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if on else None)
                atomic(save,lambda path:torch.save(bank,path))
                record("checkpoint",sha256=digest(save))
                del bank
            start=clock()
    # Save the full, restartable checkpoint once. The flat parameter
    # fingerprint is reproducible without storing a second large copy.
    final=checksum(net) if a.through==STEPS else None
    record("finished",from_step=first,through=step,seconds=seconds,rate=(step-first)*BATCH*TICKS/seconds,
           peak=torch.cuda.max_memory_allocated() if on else 0,sha256=final)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--family",choices=tuple(k[4:] for k in ARMS),required=True)
    cli.add_argument("--view",choices=VIEWS,required=True)
    cli.add_argument("--mode",choices=('bare','once'),required=True)
    cli.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    cli.add_argument("--device",choices=("cpu","cuda"),required=True)
    cli.add_argument("--parent",type=Path,required=True)
    cli.add_argument("--origin",required=True)
    cli.add_argument("--through",type=int,choices=(110,STEPS),required=True)
    cli.add_argument("--restart",type=Path)
    args=cli.parse_args()
    if bool(args.restart)!=(args.through==STEPS):
        cli.error("Restart the full run from its 110-step calibration.")
    train(args)
