"""V2N. Teach the existing move electrode to recognise its own quiet states.

Only the row that feeds the movement gate can change. The last-layer
states are sampled from the current fit, including a training-only text
channel. All table contents are private and are discarded by evaluation.
"""
import argparse
import os
import sys
import time
from pathlib import Path
from dataclasses import asdict

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F

import checkpoint as ck
from clocked import Clocked,sample,Shared
import contract as io
import release
import runtime
import world
from trainer import now


def attach(ctx):
    if isinstance(ctx.live,Shared):
        return ctx
    return ctx._replace(live=Shared(*ctx.live,sample(ctx.live.charges)))


def loaded(checkpoint,device):
    d=ck.read(checkpoint)
    seed=d["config"]["seed"]
    ck.initialise(seed)
    net=Clocked(seed).eval()
    net.load_state_dict(d["model"])
    net.core.refresh()
    net.to(device)
    return net,d


@torch.no_grad()
def collect(net,seed,device,count=16,batch=64):
    old=release.legacy()
    before=net.initial(batch)
    rows={"speech":[],"blank":[],"reach":[],"mixed":[]}
    def keep(name,x,y):
        rows[name].append(torch.cat((2.*x-1.,y[...,None].float()),-1).reshape(-1,405))
    runner=None
    for j in range(count):
        # New practice turns. No archived exam strings or test goals.
        scene=world.make(1300001+seed+10*j,world.schedule(batch,3100021+10*j),device)
        state=runtime.first(net,scene)
        if j%2==0:
            chars=torch.as_tensor(old.dw.readers(240071+seed+10*j,batch,128),device=device,dtype=torch.long)
            silence=before.charges.v4.new_zeros(batch,chars.shape[1],160)
            q,_,top=net.core(silence,before.charges,chars,torch.ones_like(chars,dtype=torch.bool))
            keep("speech",top,torch.zeros_like(chars))
            state=state._replace(live=state.live._replace(charges=q,contact=sample(q)))
        if runner is None:
            runner=runtime.Runner(net,scene,"learned")
        runner.setup(scene,state)
        views=[]
        labels=[]
        visible=[]
        for i in range(80):
            _,y,tr=runner.advance()
            views.append(runner.ctx.live.charges.v4.clone())
            labels.append(tr.move.clone())
            visible.append(y.present.bool().clone())
        x=torch.stack(views,1)
        z=torch.stack(visible,1)
        want=torch.stack(labels,1)
        keep("blank",x[~z],torch.zeros_like(want[~z]))
        # Preserve move/no-move in already reached states. Never ask the
        # readout to reproduce motion in absence or on ambiguous twins.
        if z.any():
            keep("reach" if j%2 else "mixed",x[z],want[z])
    return {k:torch.cat(parts) for k,parts in rows.items()}


def cache(out,examples):
    f=out/"practice.pt"
    with f.open("xb") as file:
        torch.save({k:x.cpu() for k,x in examples.items()},file)
    return release.digest(f.read_bytes())


def learn(args):
    base=args.checkpoint or args.warm
    if not base:
        raise ValueError("Select the pilot checkpoint with --warm")
    net,meta=loaded(base,args.device)
    seed=meta["config"]["seed"]
    continuation=bool(args.checkpoint)
    out=ck.private(args.name)
    out.mkdir(parents=True,exist_ok=False)
    source=ck.source()
    start=time.perf_counter()
    net.requires_grad_(False)
    # Optimize an independent leaf for the exact existing row. Install
    # it in place, with no new decision path or lasting table at use.
    row=torch.nn.Parameter(torch.cat((net.mouse.weight[4],net.mouse.bias[4:5])).clone())
    opt=torch.optim.Adam([row],lr=.003,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:1.)
    cfg=io.Config(seed=seed,batch=1024,ticks=1,stage="move",horizon=1000,lr=.003,device=args.device)
    if continuation:
        if meta["stamp"]!=cfg.stamp() or source["move_fit.py"]!=meta["sources"]["move_fit.py"]:
            raise ValueError("Wrong move resume configuration")
        folder=ck.locate(base).parent
        f=folder/"practice.pt"
        import json
        card=json.loads((folder/"settings.json").read_text())
        release.inv(card["examples"]==release.digest(f.read_bytes()),"Practice changed")
        data=torch.load(f,map_location=args.device,weights_only=True)
        done=meta["step"]
        opt.load_state_dict(meta["optimizer"])
        sched.load_state_dict(meta["scheduler"])
        ck.restore(meta["random"],args.device)
    else:
        data=collect(net,seed,args.device)
        done=0
    stop=args.until or cfg.horizon
    assert done<stop<=cfg.horizon
    # No fictitious stream action occurs on a frozen-activity replay.
    # Preserve all real environmental tensors from the parent checkpoint.
    ctx=attach(meta["ctx"])
    scene=meta["scene"]
    handle=cache(out,data)
    ck.record(out/"settings.json",dict(parent=ck.reference(ck.locate(base)),sources=source,
         config=asdict(cfg),counts={k:len(v) for k,v in data.items()},examples=handle,
         start=done+1,stop=stop,at=now(),usd=0))
    print(now(),args.name,"features",{k:list(v.shape) for k,v in data.items()},flush=True)
    def stats():
        with torch.no_grad():
            return {k:float(((v[:,:-1]@row[:-1]+row[-1]>=0.)!=v[:,-1].bool()).float().mean())
                    for k,v in data.items()}
    initial=stats()
    for u in range(done+1,stop+1):
        torch.manual_seed(7200001+10000*seed+u)
        parts=[]
        for kind,n in (("speech",128),("blank",256),("reach",384),("mixed",256)):
            table=data[kind]
            parts.append(table[torch.randint(len(table),(n,),device=args.device)])
        batch=torch.cat(parts)
        labels=batch[:,-1]
        opt.zero_grad(set_to_none=True)
        logits=batch[:,:-1]@row[:-1]+row[-1]
        loss=F.binary_cross_entropy_with_logits(logits,labels)
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_([row],1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if u%10==0 or u==stop or u==done+1:
            ck.log(out/"steps.jsonl",dict(step=u,loss=float(loss.detach()),grad=float(g)))
        if u%500==0 or u==stop:
            with torch.no_grad():
                net.mouse.weight[4].copy_(row[:-1])
                net.mouse.bias[4].copy_(row[-1])
            saved=ck.save(out,net,opt,sched,ctx,scene,cfg,u,source,{})
    report=dict(from_step=done+1,through=stop,elapsed=time.perf_counter()-start,
         before=initial,after=stats(),changed=405,checkpoint=ck.reference(saved),usd=0)
    ck.record(out/"summary.json",report)
    print(report,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--warm")
    cli.add_argument("--checkpoint")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--until",type=int)
    learn(cli.parse_args())
