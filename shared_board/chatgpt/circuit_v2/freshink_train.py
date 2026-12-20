"""FRESHINK. Change the objective on one SPINDLE stream.

For each family, seed and reading variant, run a trial through 110 and restart
from update 100 in a second process. The model never receives the high
four bits describing how its next contact is scored.
"""
from contextlib import nullcontext
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import assign,arc,count,digest,detached,make,proof,setup,signature,store,weights,atomic
from book_stream import CODE,ANSWER
from refrain_cell import Refrain
from hashlib import sha256
import numpy as np
import torch
from torch.nn import functional as F

FAMILIES={"balladlarge":("large","rivet"),"briefbase":("small","rail"),
          "equalres":("small","resgru")}
MODES=("bare","once")
STEPS=10240
BATCH,TICKS=16,256
ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
FILES=("freshink_train","refrain_cell","book_cell","book_rivet","book_affix","book_control",
       "book_pin","book_cadenza","book_pledge","book_residual","book_glint","book_scan",
       "book_train","book_stream")
GOLD,EDGE,FACT=4096,8192,16384


def sources():
    return {s:digest(Path(__file__).with_name(s+".py")) for s in FILES}


def parent(family,seed,base,origin,mode,fast):
    size,kind=FAMILIES[family]
    if seed not in (1,2,3) or mode not in MODES:
        raise ValueError("arm")
    if family!="balladlarge" and mode!="bare":
        raise ValueError("control")
    net=make(kind,size,fast) if mode=="bare" else Refrain(size,fast,1)
    if digest(base)!=origin:
        raise ValueError("parent checksum")
    assign(base,net)
    h=sha256()
    for p in net.parameters():
        h.update(p.detach().cpu().numpy().astype("<f4",copy=False).tobytes())
    if h.hexdigest()!=origin:
        raise ValueError("model differs from loaded parameters")
    return net


def inputs(root,seed,device):
    path=root/("v2spindledata"+str(seed))
    m=json.loads((path/"settings.json").read_bytes())
    file=path/"stream.u16"
    assert m["seed"]==seed and (m["steps"],m["batch"],m["ticks"])==(STEPS,BATCH,TICKS)
    assert m["alphabet"]==ALPHABET and m["overlap"]==0 and m["sha256"]==digest(file)
    stream=np.fromfile(file,dtype="<u2").reshape(BATCH,STEPS*TICKS+1)
    assert (stream[:,0]==0).all() and np.all((stream&CODE)!=7)
    assert np.count_nonzero(stream&GOLD)==m["linked"]
    assert np.count_nonzero(stream&ANSWER)==m["reply"]
    assert np.count_nonzero(stream&FACT)==m["brief"]
    return torch.from_numpy(stream.astype(np.int32)).to(device),m


VIEWS=("select","even")


def multiplier(weight,target,view):
    """Compare selected teaching with the same mass across all positions.

    Metadata applies only in the loss. A chapter can span many chunks.
    Multiplying the ordinary text by .02 changes neither the observations
    nor the normalization denominator of the other streams.
    """
    assert view in VIEWS and weight.shape==target.shape
    assert weight.shape[0]==BATCH
    mark=target[3]
    plain=((mark&ANSWER)!=0)&((mark&(GOLD|EDGE|FACT))==0)&((mark&CODE)>=8)
    curve=torch.where(plain,.02,1.)
    if view=="even":
        amount=(weight[3]*curve).sum()/weight[3].sum().clamp_min(1.e-8)
        curve=amount.expand_as(curve)
    factor=torch.ones_like(weight)
    factor[3]=curve
    return factor


def purpose(logits,target,view):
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
    factor=multiplier(weight,target,view)
    loss=((weight*factor*cost).sum(1)/weight.sum(1).clamp_min(1.)).mean()
    counts=[]
    for select in (teacher,word,short,end):
        counts.extend(((cost.detach()*select).sum(),select.sum()))
    return loss,torch.stack(counts)


def piece(stream,step):
    pair=stream[:,(step-1)*TICKS:step*TICKS+1]
    assert pair.shape==(BATCH,TICKS+1)
    return (pair[:,:-1]&CODE).long(),pair[:,1:]


def groups(net,large):
    return [dict(params=list(net.parameters()),peak=.00006 if large else .00015)]


def train(a):
    setup(a.device,94517+a.seed)
    t0=time.monotonic()
    out=a.out
    stream,data=inputs(a.data,a.seed,a.device)
    assert data["lines"].count("craft")==1 and data["lines"][3]=="craft"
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
    net=parent(a.family,a.seed,a.parent,a.origin,a.mode,on)
    net=net.to(a.device)
    step=0
    sample,_=piece(stream,1)
    check={}
    with torch.no_grad(),amp():
        v,s=net(sample)
        assert torch.isfinite(v).all()
        check["exact_parameters"]=True
        check.update(symbols=v.shape[0]*v.shape[1],state=sum(z.numel() for b in s for z in b)//BATCH)
        del v,s
    params=groups(net,a.family=="balladlarge")
    cfg=dict(view=a.view,ordinary_scale=.02,row=3,family=a.family,seed=a.seed,mode=a.mode,count=count(net),origin=a.origin,data=data["sha256"],
             code=sources(),device=a.device,amp=on,alphabet=ALPHABET,initial=check,steps=STEPS,
             batch=BATCH,length=TICKS,lr=[p["peak"] for p in params],clip=1.,warm=160,
             algorithm="AdamW(.9,.95,.08)",torch=str(torch.__version__),
             condition=data["test"],package=digest(a.data/("v2spindledata"+str(a.seed))/"settings.json"))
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
        step+=1
        contact,targets=piece(stream,step)
        for group in opt.param_groups:
            group["lr"]=arc(step,STEPS,group["peak"],160)
        opt.zero_grad(set_to_none=True)
        with amp():
            logits,next_state=net(contact,state)
        loss,counts=purpose(logits,targets,a.view)
        loss.backward()
        mag=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if a.mode!="bare" and step==2:
            grads={}
            for module in ("fan","probe","intensity","spread"):
                norm=float(getattr(net,module).weight.grad.norm())
                assert math.isfinite(norm) and norm>0.
                grads[module]=norm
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
            if step==100 or step%2560==0:
                save=out/f"u{step:06d}.pt"
                bank=dict(hash=identity,step=step,model=net.state_dict(),opt=opt.state_dict(),
                          live=state,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if on else None)
                atomic(save,lambda path:torch.save(bank,path))
                record("checkpoint",sha256=digest(save))
                del bank
            start=clock()
    final=weights(out/"parameters.f32",net) if a.through==STEPS else None
    record("finished",from_step=first,through=step,seconds=seconds,rate=(step-first)*BATCH*TICKS/seconds,
           peak=torch.cuda.max_memory_allocated() if on else 0,sha256=final)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--family",choices=tuple(FAMILIES),required=True)
    cli.add_argument("--view",choices=VIEWS,required=True)
    cli.add_argument("--mode",choices=MODES,required=True)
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
