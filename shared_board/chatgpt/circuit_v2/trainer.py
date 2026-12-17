"""Fit V2 on its own visual trajectories with a training-only movement teacher."""
from datetime import datetime, timezone
from dataclasses import asdict
import math
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import checkpoint as ck
import contract as io
from companion import Circuit
from runtime import Runner, first, Context
import world


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def loss(motor,y):
    drive=motor[...,:5].sigmoid()
    v=io.speed(drive)/io.CAP
    tgt=y.velocity/io.CAP
    def mean(x,mask):
        return (x*mask).sum()/mask.sum().clamp_min(1.)
    motion=F.smooth_l1_loss(v,tgt,beta=.10,reduction="none").mean(-1)
    velocity=mean(motion,y.move)
    hold=mean(motion,1.-y.move)
    switch=F.binary_cross_entropy_with_logits(motor[...,4],y.move,reduction="none")
    move=.5*(mean(switch,y.move)+mean(switch,1.-y.move))
    gaze=mean(F.smooth_l1_loss(motor[...,5:7].tanh(),y.gaze,reduction="none").mean(-1),y.present)
    accel=mean(((v.diff(dim=1)-tgt.diff(dim=1))**2).sum(-1),y.move[:,1:]*y.move[:,:-1])
    total=velocity+.25*hold+move+.2*gaze+.05*accel
    return total,dict(active=velocity,idle=hold,move=move,gaze=gaze,acceleration=accel)


def start(cfg,model,step,prev,classes):
    stream={"small":310007,"smoke":110003,"pilot":210011}[cfg.stage]+cfg.seed
    i=(step-1)*cfg.batch
    if cfg.stage=="small":
        scene=world.make(stream,[0,1,0,2],cfg.device)
        ctx=first(model,scene)
        use=np.zeros(4,bool)
    else:
        codes=classes[i:i+cfg.batch]
        scene=world.make(stream+10*(step-1),codes,cfg.device)
        if prev is None:
            ctx=first(model,scene)
        else:
            ctx=Context(prev.live,prev.body,world.begin(prev.body),torch.zeros_like(prev.tick))
        ratio=(step-1)/cfg.horizon
        fraction=0. if ratio<.25 else .5 if ratio<.5 else .8 if ratio<.75 else 1.
        count=round((i+cfg.batch)*fraction)-round(i*fraction)
        use=np.random.default_rng(stream+step*31).permutation(cfg.batch)<count
    return scene,ctx,torch.as_tensor(use,device=cfg.device)


def train(args):
    previous=ck.read(args.checkpoint) if args.checkpoint else None
    if previous:
        cfg=io.Config(**previous["config"])
        done=previous["step"]
    else:
        pilot=args.stage=="pilot"
        cfg=io.Config(seed=args.seed,batch=16 if pilot else 4,ticks=128 if pilot else 64,
                      stage=args.stage,horizon={"small":12,"smoke":200,"pilot":2000}[args.stage],
                      device=args.device)
        done=0
    ck.initialise(cfg.seed)
    stop=args.until or cfg.horizon
    if not done<stop<=cfg.horizon:
        raise ValueError("Specify an end beyond the saved step and within the registered horizon")
    folder=ck.private(args.name)
    folder.mkdir(parents=True,exist_ok=False)
    sources=ck.source()
    net=Circuit(cfg.seed)
    if previous or args.warm:
        chosen=previous or ck.read(args.warm)
        net.load_state_dict(chosen["model"])
        # The original physical matrices were built on CPU. Rebuilding
        # them on a different device introduced measurable resume drift.
        net.core.refresh()
    net.to(cfg.device)
    weights=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.Adam(weights,lr=cfg.lr,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:1.)
    ctx=None
    traces={}
    base=None
    if previous or args.warm:
        if previous:
            for key in ("core.py","companion.py","sensor.py","world.py","contract.py","runtime.py","trainer.py"):
                if sources[key]!=previous["sources"][key]:
                    raise ValueError("Training source mismatch "+key)
            opt.load_state_dict(chosen["optimizer"])
            sched.load_state_dict(chosen["scheduler"])
        assert chosen["config"]["seed"]==cfg.seed
        source=ck.read(args.checkpoint or args.warm,cfg.device)
        ctx=source["ctx"]
        if not previous:
            if cfg.batch!=len(ctx.tick):
                # At a new experiment use independent worlds, never a partial stream.
                ctx=None
        else:
            assert chosen["stream_position"]==done*cfg.ticks
            ck.restore(chosen["random"],cfg.device)
            traces=source["traces"]
        base=ck.reference(ck.locate(args.checkpoint or args.warm))
        del source,chosen
    del previous
    summary=dict(run=args.name,started=now(),config=asdict(cfg),stamp=cfg.stamp(),
                 sources=sources,base=base,start=done+1,end=stop,dimensions=net.dimensions(net.initial(1)),
                 torch=str(torch.__version__),numpy=np.__version__,cuda=str(torch.version.cuda),
                 graph=not args.eager,usd=0)
    ck.record(folder/"settings.json",summary)
    seed={"small":310007,"smoke":110003,"pilot":210011}[cfg.stage]+cfg.seed
    classes=world.schedule(cfg.batch*cfg.horizon,seed)
    runner=None
    elapsed=0.
    wall=time.perf_counter()
    first_step=done+1
    hist=[]
    print(now(),args.name,done,"->",stop,cfg.stamp()[:12],flush=True)
    def sync():
        if cfg.device=="cuda":
            torch.cuda.synchronize()
    for u in range(done+1,stop+1):
        t=time.perf_counter()
        scene,ctx,control=start(cfg,net,u,ctx,classes)
        if runner is None:
            runner=Runner(net,scene,"train",graph=not args.eager)
        runner.setup(scene,ctx,control)
        opt.zero_grad(set_to_none=True)
        packets,target,actions=runner.collect(cfg.ticks,True)
        start_q=ctx.live.charges
        ctx=io.detach(runner.ctx,True)
        # Reconstruct the exact observed sequence without differentiating
        # through the UI or crop selection. The core retains its gradients.
        q,_,top,motor=net.sequence(packets,start_q)
        total,parts=loss(motor,target)
        total.backward()
        if any(w.grad is None for w in weights):
            raise RuntimeError("Disconnected active parameter")
        gn=torch.nn.utils.clip_grad_norm_(weights,1.,error_if_nonfinite=True)
        delta=(motor[...,:5].detach().sigmoid()-actions["drives"]).abs().amax()
        delta4=(q.v4.detach()-ctx.live.charges.v4).abs().amax()
        mix=net.core.mix.weight.grad.norm()
        eye=net.retina.receptors[0].weight.grad.norm()
        motor_g=net.mouse.weight.grad.norm()
        opt.step()
        sched.step()
        stats=dict(loss=total,**parts,grad=gn,eye_grad=eye,mix_grad=mix,head_grad=motor_g,
                delta=delta,delta4=delta4,demos=(~control).float().mean(),moving=actions["decisions"].float().mean())
        row=dict(step=u,**dict(zip(stats,torch.stack([s.detach() for s in stats.values()]).tolist())))
        if cfg.stage=="smoke" and 101<=u<=110:
            traces[u]={**actions,"loss":total.detach().clone(),"state":io.detach(ctx,True),
                       "visual":packets.optical,"motor":motor.detach()}
        if cfg.stage=="smoke" and u>110:
            traces={}
        sync()
        row["seconds"]=time.perf_counter()-t
        elapsed+=row["seconds"]
        hist.append(row)
        ck.log(folder/"steps.jsonl",row)
        if u in (first_step,2,10,110,stop) or u%50==0:
            print(now(),u,"loss %.5f active %.5f move %.4f grad %.4f eye %.3g replay %.3g %.3fs"%
                 (row["loss"],row["active"],row["moving"],row["grad"],row["eye_grad"],row["delta"],row["seconds"]),flush=True)
        panel=cfg.stage=="pilot" and u%250==0
        if panel or u==stop or (cfg.stage=="smoke" and u in (100,110)):
            if not all(bool(w.detach().isfinite().all()) for w in weights):
                raise ValueError("Non-finite checkpoint")
            saved=ck.save(folder,net,opt,sched,ctx,scene,cfg,u,sources,traces)
            if u==110 and args.compare:
                result=ck.compare(saved,args.compare)
                ck.record(folder/"replay.json",result)
                print("replay",result,flush=True)
                if not result["passed"]:
                    raise RuntimeError("Restart diverged")
            if panel:
                from evaluate import panel_test
                panel_test(net,cfg.seed,folder/f"dev_{u:06}.json",cfg.device)
    used=time.perf_counter()-wall
    n=len(hist)
    report=dict(run=args.name,ended=now(),from_step=first_step,through=stop,
            count=n,seconds=used,training_seconds=elapsed,ticks_per_sec=cfg.ticks*cfg.batch*n/elapsed,
            updates_sec=n/elapsed,training_ticks=cfg.ticks*cfg.batch*n,
            first=hist[0],last=hist[-1],max_replay=max(x["delta"] for x in hist),
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if cfg.device=="cuda" else None,
            checkpoint=ck.reference(saved),usd=0)
    ck.record(folder/"summary.json",report)
    print(now(),report["checkpoint"],round(report["ticks_per_sec"],1),"stream ticks/s",flush=True)
    return report
