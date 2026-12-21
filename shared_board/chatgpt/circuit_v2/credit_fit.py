"""SCRIPTORIUMR. Hold the deployed memory fixed in form. Extend its training derivative."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
from pathlib import Path
import sys
import json
import math
import time
import shutil
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_fit as detached_fit
from scriptorium_fit import (SEAL,source,data,read,parent,original,wrap,agree,retrieve,paired,
                             WARM,arc,proof,signature,store,atomic,detached,setup,count,digest,
                             checksum,piece,purpose,BATCH,TICKS,old,Monitor,hinge_kernel)
from credit_cases import TAU,STEPS,PARENTS,COURSES,SEED,lock,ROWS
from credit_cell import Practice,zero,SIZE

FILES=detached_fit.FILES+("credit_fit","credit_cell","credit_cases")


def code():
    return {s:digest(Path(__file__).with_name(s+".py")) for s in FILES}


def folder(h,a,i,k,phase="fit"):
    return h/("v2credit"+phase+k+a+str(i))


def reference(h,a,i,k):
    p=detached_fit.folder(h,a,i,k,"pre")
    record=read(p/"approved.json")
    assert record["steps"]==digest(p/"steps.jsonl")
    start=old.lines(p/"steps.jsonl")[0]
    assert start["configuration"]==record["settings"] and start["step"]==0
    return record,start


def method(h,a,i,k,src,course):
    assert k=="early"
    base=detached_fit.method(h,a,i,k,src,course)
    record,start=reference(h,a,i,k)
    assert record["settings"]==signature(base)
    return dict(base,code=code(),baseline=record["settings"],start=start["model"],
                teacher=SIZE,additional=lock(),method="deposit_linear")


def verify(cfg,rows,receipt,pre):
    answer=detached_fit.verify(cfg,rows,receipt,pre)
    assert cfg["teacher"]==SIZE and cfg["additional"]==lock()
    if pre:
        assert rows[0]["model"]==cfg["start"]
    activity=0
    for r in rows:
        if r["kind"]=="train":
            z=r["deposit"]
            assert len(z)==6 and all(math.isfinite(v) for v in z)
            assert min(z[0],z[1],z[3],z[4],z[5])>=0
            assert int(z[5])==z[5]<=r["n"]
            assert z[0]>0 or z[5]==0
            activity+=int(z[5])
    assert activity>0
    return answer


def practice(h,a,i,k,phase,monitor,out):
    setup("cuda",SEED+i)
    src,path=source(h,a,i)
    samples,ref,course=data(h,i,k)
    cfg=method(h,a,i,k,src,course)
    store(out/"settings.json",cfg)
    stream=torch.from_numpy(samples.astype(np.int32)).to("cuda")
    del samples
    pairs=torch.from_numpy(ref.astype(np.int64)).to("cuda")
    base=original(a,path,cfg)
    net=Practice(base,k,True).to("cuda")
    assert count(net)==cfg["total"] and checksum(net)==cfg["start"]
    base.to("cuda")
    matched=agree(net,base,stream)
    initial=checksum(base)
    assert initial==cfg["parent"] and matched==BATCH*TICKS
    del base
    groups=[dict(params=list(m.parameters()),peak=lr)
            for m,lr in zip((net.base,net.goal,net.trace),cfg["lr"],strict=True)]
    opt=torch.optim.AdamW(groups,lr=0.,betas=tuple(cfg["betas"]),weight_decay=cfg["decay"],fused=True)
    state=net.initial(BATCH)
    credit=zero(net.trace,BATCH)
    step=0
    pre=phase=="pre"
    through=110 if pre else STEPS
    prior=folder(h,a,i,k,"pre")
    if not pre:
        check=read(prior/"proof.json")
        bank=retrieve(prior,cfg,100)
        net.load_state_dict(bank["model"])
        assert checksum(net)==bank["weights"]
        opt.load_state_dict(bank["opt"])
        state=tuple(tuple(z.to("cuda") for z in layer) for layer in bank["live"])
        credit=bank["sensitivity"].to("cuda")
        assert credit.shape==zero(net.trace,BATCH).shape
        torch.set_rng_state(bank["cpu"])
        torch.cuda.set_rng_state(bank["gpu"])
        step=100
        del bank
    def clock():
        torch.cuda.synchronize()
        return time.monotonic()
    def record(label,**kw):
        v=dict(kind=label,step=step,**kw)
        with (out/"steps.jsonl").open("a",encoding="ascii") as f:
            f.write(json.dumps(v,allow_nan=False,sort_keys=True)+"\n")
        if label!="train" or step in (1,100,110,256,512,768,STEPS):
            print(label,step,v.get("rate",""),flush=True)
    entry=step
    record("start",model=checksum(net),configuration=signature(cfg),parity=matched,
           inherited=initial,
           initial_scalars=sum(t.numel() for b in state for t in b)//BATCH)
    stats=[]
    losses=[]
    decisions=[]
    seconds=0.
    chunk=step
    started=clock()
    while step<through:
        if step:
            monitor(step)
        step+=1
        x,y=piece(stream,step)
        for g in opt.param_groups:
            g["lr"]=arc(step,STEPS,g["peak"],WARM)
        opt.zero_grad(set_to_none=True)
        previous=state[-1][0].requires_grad_(True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits,tail=net(x,state)
        normal,counts=purpose(logits,y)
        extra=paired(logits,y,pairs[:,(step-1)*TICKS+1:step*TICKS+1])
        loss=normal+cfg["alpha"]*extra
        loss.backward()
        credit,signal=net.trace.finish(credit,previous)
        # Trace before the ordinary global clip. Preserve every term of the original loss.
        transferred=torch.cat((signal,(signal[:1]>0.).float()))
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"])
        if step in (1,2,100,110,STEPS):
            gradients=[sum(float(p.grad.norm()) for p in g["params"] if p.grad is not None)
                        for g in opt.param_groups]
            assert all(math.isfinite(v) and v>0. for v in gradients)
            first=float(net.trace.contacts.weight.grad.norm())
            last=float(net.trace.send.weight.grad.norm())
            assert (first==0. if step==1 else first>0.) and last>0.
            record("flow",gradients=gradients,inward=first,outward=last)
        opt.step()
        state=detached(tail)
        if 100<step<=110:
            decisions.append(logits.detach().argmax(-1))
            losses.append(loss.detach())
        stats.append(torch.cat((torch.stack((loss.detach(),norm,normal.detach(),extra.detach())),counts,transferred)))
        if step%64==0 or step in (1,100,110,through):
            period=clock()-started
            seconds+=period
            table=torch.stack(stats).cpu().numpy()
            assert len(table)==step-chunk and np.isfinite(table).all()
            record("train",n=len(table),rate=len(table)*TICKS*BATCH/period,seconds=period,
                 loss=float(table[:,0].mean()),grad=float(table[:,1].mean()),max_grad=float(table[:,1].max()),
                 ordinary=float(table[:,2].mean()),comparison=float(table[:,3].mean()),
                 costs=table[:,4:-6].astype("float64").sum(0).reshape(4,2).tolist(),
                 deposit=table[:,-6:].astype("float64").sum(0).tolist(),
                 lr=[p["lr"] for p in opt.param_groups])
            stats.clear()
            chunk=step
            if step==110:
                q=proof(net,opt,state+((credit,),),decisions,losses)
                if not pre:
                    assert q==check
                    record("resume",receipt=signature(q),matched=q["n"])
                store(out/"proof.json",q)
                losses.clear()
                decisions.clear()
            if step in (100,STEPS):
                flat=checksum(net)
                target=out/("u%06d.pt"%step)
                obj=dict(hash=signature(cfg),step=step,model=net.state_dict(),opt=opt.state_dict(),
                    live=state,sensitivity=credit,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),weights=flat)
                atomic(target,lambda p:torch.save(obj,p))
                record("checkpoint",sha256=digest(target),flat=flat)
                del obj
            started=clock()
    record("finished",rate=(step-entry)*TICKS*BATCH/seconds,peak=torch.cuda.max_memory_allocated(),
        seconds=seconds,weights=checksum(net),through=through,entry=entry)
    return cfg


def run(h,a,i,k,phase,attempt=1):
    assert sys.flags.isolated and not sys.flags.optimize and torch.cuda.is_available()
    pre=phase=="pre"
    target=folder(h,a,i,k,phase)
    if target.exists() or (not pre and not (folder(h,a,i,k,"pre")/"approved.json").is_file()):
        raise FileExistsError("phase not available")
    if shutil.disk_usage(h).free//2**20<12288+790:
        raise RuntimeError("Disk reserve")
    slot=folder(h,a,i,k,"home")/(phase+str(attempt))
    slot.mkdir(exist_ok=False,parents=True)
    out=slot/"work"
    out.mkdir()
    control=Monitor(slot,phase)
    store(slot/"settings.json",dict(arm=a,seed=i,version=k,phase=phase,attempt=attempt,
           code=code(),held=lock(),course=SEAL))
    try:
        control(0,True)
        hinge_kernel.enable()
        cfg=practice(h,a,i,k,phase,control,out)
        end=110 if pre else STEPS
        control(end,True)
        assert read(out/"settings.json")==cfg
        rows=old.lines(out/"steps.jsonl")
        q=read(out/"proof.json")
        proof=verify(cfg,rows,q,pre)
        assert proof["sha256"]==digest(out/("u%06d.pt"%proof["step"]))
        if not pre:
            assert q==read(folder(h,a,i,k,"pre")/"proof.json")
        record=dict(phase=phase,attempt=attempt,step=end,samples=digest(slot/"samples.jsonl"),
                    checks=control.n,cooling=control.seconds,wall=time.monotonic()-control.start,
                    settings=signature(cfg),steps=digest(out/"steps.jsonl"),proof=signature(q),
                    checkpoint=proof["sha256"],flat=proof["flat"])
        store(out/"approved.json",record)
        if target.exists():
            raise FileExistsError("another finished phase")
        out.rename(target)
        store(slot/"verified.json",record)
        print(a,i,k,phase,"verified",round(record["wall"]),round(record["cooling"]),flush=True)
    except BaseException as exc:
        store(slot/"stopped.json",dict(kind=type(exc).__name__,seconds=time.monotonic()-control.start,
                             checks=control.n,step=control.step))
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=COURSES)
    cli.add_argument("phase",choices=("pre","fit"))
    cli.add_argument("--attempt",type=int,default=1)
    run(**vars(cli.parse_args()))
