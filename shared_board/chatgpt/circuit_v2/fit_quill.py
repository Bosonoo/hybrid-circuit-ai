"""Fit native write offsets with no new cell, learned readout or observer.

A step is four independent conversations. Answers in practice are loss targets.
At the boundary no conversation is live. The next four derive from the index.
"""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
import assembly
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
import quill_world as q
import release
from trainer import now
from visit_full import fp,write


PARAM="core.cfb.links.w_b"
STAGE="rehearse_quill"
PARAMETERS={STAGE:PARAM,"rehearse_nib":"core.cfb.links.w_x"}
STEPS=60
HALF=30
REPLAY=10
LR=.04
BOUND=1.5
COST=.001


def select(net,stage=STAGE):
    net.requires_grad_(False)
    key=PARAMETERS[stage]
    bias=net.get_parameter(key).requires_grad_(True)
    expected=(4,) if stage==STAGE else (65,4)
    assert tuple(bias.shape)==expected and list(k for k,p in net.named_parameters() if p.requires_grad)==[key]
    return bias


def lesson(model,packet):
    x,y,w=packet
    batch,ticks=x.shape
    valid=torch.ones_like(x,dtype=torch.bool)
    zero=w.new_zeros(batch,ticks,160)
    _,out,_=model(zero,model.initial(batch),x,valid)
    assert out.shape[:2]==x.shape
    answer=F.cross_entropy(out.transpose(1,2),y,reduction="none")
    loss=(answer*w).sum(1).mean()
    chosen=out.detach().argmax(2)
    active=w>0
    return loss,chosen[active],int(((chosen!=y)&active).sum())


def setup(net,stage=STAGE):
    bias=select(net,stage)
    adam=torch.optim.Adam([bias],lr=LR,foreach=False)
    scheduler=torch.optim.lr_scheduler.LambdaLR(adam,lambda _:1.)
    return bias,adam,scheduler


def learn(model,plan,pool,original,i):
    bias,adam,schedule=plan
    adam.zero_grad(set_to_none=True)
    data=q.batch(i,pool)
    err,decisions,wrong=lesson(model,data)
    loss=err+COST*(bias-original).square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_([bias],1.,error_if_nonfinite=True)
    adam.step()
    schedule.step()
    with torch.no_grad():
        bias.copy_(original+(bias-original).clamp(-BOUND,BOUND))
        assert torch.isfinite(bias).all()
    return dict(step=i,ticks=data[0].numel(),answers=len(decisions),errors=wrong,
                objective=float(loss.detach()),cross_entropy=float(err.detach()),grad=float(norm),
                delta=(bias.detach()-original).flatten().tolist(),
                choices=release.digest(decisions.contiguous().numpy().tobytes()))


def snapshot(net,cfg,plan,original,i,hist,meta,src):
    _,adam,sched=plan
    return dict(model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),step=i,
        release=release.MANIFEST,sources=src,adam=adam.state_dict(),scheduler=sched.state_dict(),
        rng=ck.rng("cpu"),stream=dict(next_batch=i+1,batch=q.BATCH,active=0),original=original,
        history=list(hist),about=meta)


def restore(path):
    net,d=assembly.load(path,"cpu")
    assert d["config"]["stage"] in PARAMETERS and d["step"]+1==d["stream"]["next_batch"]
    plan=setup(net,d["config"]["stage"])
    plan[1].load_state_dict(d["adam"])
    plan[2].load_state_dict(d["scheduler"])
    ck.restore(d["rng"],"cpu")
    return net,plan,d


def check(path,expect,pool,until):
    net,plan,d=restore(path)
    rows=[]
    for i in range(d["step"]+1,until+1):
        rows.append(learn(net.core,plan,pool,d["original"],i))
    gold=expect["history"][-len(rows):]
    actions=all(r["choices"]==s["choices"] for r,s in zip(rows,gold,strict=True))
    gaps={k:ck.differences(x,expect[k]) for k,x in (
        ("model",net.state_dict()),("adam",plan[1].state_dict()),("scheduler",plan[2].state_dict()))}
    scalar=max(abs(s[k]-r[k]) for s,r in zip(gold,rows,strict=True) for k in ("objective","grad"))
    result=dict(gaps=gaps,loss_gradient=scalar,discrete=actions,updates=len(rows))
    result["passed"]=actions and max(scalar,*gaps.values())<=1.e-6
    return result


def fit(a):
    t=time.perf_counter()
    net,parent=assembly.load(a.checkpoint,"cpu")
    seed=net.core.seed
    assert parent["config"]["stage"]=="rehearse_dock"
    info=parent_check(a.checkpoint,"dock.json")
    assert info["verified"] and seed==info["seed"]
    stage="rehearse_"+a.target
    key=PARAMETERS[stage]
    cfg=replace(Config(**parent["config"]),stage=stage,batch=q.BATCH,horizon=STEPS,
                device="cpu",lr=LR,ticks=0)
    src=ck.source()
    release.legacy().cl.FAST["on"]=False
    pool,held=q.catalog()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=info["sha256"],
        steps=STEPS,device="cpu",parameter=key,trainable=net.get_parameter(key).numel(),lr=LR,clip=1.,max_delta=BOUND,
        cost=COST,batch=q.BATCH,origin=q.SEED,privileged="direct teacher-forced characters",
        os_input=False,usd=0.,pool=len(pool),held=len(held))
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,config=asdict(cfg)))
    plan=setup(net,cfg.stage)
    original=plan[0].detach().clone()
    hist=[]
    start=time.perf_counter()
    for i in range(1,STEPS+1):
        row=learn(net.core,plan,pool,original,i)
        hist.append(row)
        with (folder/"progress.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        if i==1 or i%10==0:
            print(i,round(row["cross_entropy"],6),row["errors"],row["answers"],
                  row["delta"] if len(row["delta"])==4 else (min(row["delta"]),max(row["delta"])),flush=True)
        if i in (HALF,HALF+REPLAY,STEPS):
            obj=snapshot(net,cfg,plan,original,i,hist,meta,src)
            if i==HALF:
                saved=write(folder,f"u{i:06}",obj)
            elif i==HALF+REPLAY:
                proof=check(saved,obj,pool,i)
                ck.record(folder/"replay.json",proof)
                assert proof["passed"]
            else:
                final=write(folder,f"u{i:06}",obj)
    seconds=time.perf_counter()-start
    after,stored=assembly.load(final,"cpu")
    assert ck.differences(after.state_dict(),net.state_dict())==0.
    altered=[k for k,v in stored["model"].items() if not torch.equal(v,parent["model"][k])]
    assert altered==[key],altered
    dims=after.dimensions(after.initial(1))
    assert all(dims[key]==info["dimensions"][key] for key in ("active_legacy","additions","state"))
    ck.record(folder/(a.target+".json"),dict(**meta,verified=True,checkpoint=final,sha256=fp(final),
             elapsed=time.perf_counter()-t,seconds=seconds,replay=proof,dimensions=dims,
             delta=hist[-1]["delta"],ticks=sum(r["ticks"] for r in hist),
             first=hist[0]["objective"],last=hist[-1]["objective"]))
    print(final,seconds,proof,flush=True)


def resume(a):
    torch.set_num_threads(1)
    net,plan,d=restore(a.resume)
    release.legacy().cl.FAST["on"]=False
    cfg=Config(**d["config"])
    assert d["step"]==HALF and cfg.horizon==STEPS
    pool,_=q.catalog()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    h=list(d["history"])
    for i in range(d["step"]+1,STEPS+1):
        h.append(learn(net.core,plan,pool,d["original"],i))
    obj=snapshot(net,cfg,plan,d["original"],STEPS,h,d["about"],ck.source())
    saved=write(folder,f"u{STEPS:06}",obj)
    ref=a.resume.split("/")[0]+f"/u{STEPS:06}.pt"
    gold=ck.read(ref)
    results={k:ck.differences(gold[k],obj[k]) for k in (
        "model","history","scheduler","adam","stream","rng","original","config")}
    ck.record(folder/"replayed.json",dict(source=a.resume,reference=ref,saved=saved,gaps=results,
                                         at=now(),steps=STEPS-d["step"],usd=0.,os_input=False))
    print(saved,results)
    assert not any(results.values())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--target",choices=("quill","nib"),default="quill")
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint")
    group.add_argument("--resume")
    a=p.parse_args()
    resume(a) if a.resume else fit(a)
