"""Teach a signed near-target motion on a frozen circuit's actual voltages."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn.functional as F

import assembly
import checkpoint as ck
import contract as io
from ease import Ease,GAIN
import linger
import surface as ui
from tight_wave import Tight
from trainer import now
from visit_full import fp

START=11750087
TICKS=16
N=64
MINI=1024


def layout(origin):
    # A practice perturbation. Neither the positions of the targets nor
    # the perturbation labels enter the sensory contract or driver.
    task=ui.make(origin,[(ui.POINT,ui.NORMAL)]*N,"cpu","train")
    scene=task.screen
    gen=np.random.default_rng(origin+109)
    a=gen.uniform(0.,np.pi*2,N)
    r=gen.uniform(.25,3.25,N)
    d=torch.tensor(np.stack((np.cos(a)*r,np.sin(a)*r),1),dtype=torch.float32)
    cursor=(scene.target[:,0]+d).clamp(1.,126.)
    scene=scene._replace(start=cursor,appear=torch.zeros_like(scene.appear))
    return task._replace(screen=scene)


@torch.no_grad()
def collect(net,seed,folder):
    net.bypass=True
    columns=[]
    state=None
    raw=0
    for j in range(8):
        seed_value=START+seed+1009*j
        task=layout(seed_value)
        before=ui.start(net,task,state)
        body=before.body._replace(cursor=task.screen.start,displacement=torch.zeros_like(task.screen.start),
                                 residual=torch.zeros_like(task.screen.start))
        state=before._replace(body=body)
        if j:
            assert before.live is state.live
        for _ in range(TICKS):
            obs,e=linger.observe(task,state)
            y,st,packet=net.tick(obs,state.live)
            v=net.pattern(st,packet)
            weight=net.bridge(obs,st,packet)
            displacement=e.centre-obs.cursor
            r=displacement.norm(dim=1)
            vel=.30*displacement
            vel=vel*(.55/vel.norm(dim=1,keepdim=True).clamp_min(.55))
            go=(r>.75).float()
            proposal=io.propose(y,state.body)
            raw+=int((proposal.buttons.bool().any(1)|proposal.keys.bool().any(1)|(proposal.wheel!=0)).sum())
            b=io.apply(state.body,proposal)
            columns.append((v,vel,go,weight,r))
            state=state._replace(live=st,body=b,t=state.t+1,age=state.age+1)
        ck.log(folder/"practice.jsonl",dict(group=j,origin=seed_value,streams=N,ticks=TICKS,device_proposals=raw))
    net.bypass=False
    data=tuple(torch.cat(z) for z in zip(*columns))
    return data,state,task,raw


def metrics(net,table):
    x,v,go,g,r=table
    with torch.no_grad():
        vel,choice=net.correct(x)
        rmse=float((vel-v).square().mean().sqrt())
        cosine=F.cosine_similarity(vel,v)
        eligible=(r>1.25)&(r<2.)&(g>.2)
        return dict(ready=int(eligible.sum()),on=int(((choice>0)&eligible).sum()),
               pointing=int(((cosine>.75)&eligible).sum()),rmse=rmse,
               gate_mean=float(g.mean()),correct=int(((choice>0)==go.bool()).sum()))


def fit(a,cls=Ease,stage="rehearse_ease"):
    then=time.perf_counter()
    src=ck.source()
    base,d=assembly.load(a.checkpoint,"cpu")
    assert type(base) is Tight
    scale=json.loads((ck.locate(a.checkpoint).parent/"scale.json").read_text())
    assert scale["verified"] and scale["sha256"]==fp(a.checkpoint)
    for name in ("core","wave_field","contract","sensor","ink_board","affirm","refocus","tight_wave",
                 "actuator","pen","turn","linger","surface","joined","settle"):
        assert src[name+".py"]==d["sources"][name+".py"],name
    seed=base.core.seed
    net=cls(seed).eval()
    missing=net.load_state_dict(base.state_dict(),strict=False)
    assert set(missing.missing_keys)=={"align.weight","align.bias"} and not missing.unexpected_keys
    net.core.refresh()
    net.requires_grad_(False)
    net.align.requires_grad_(True)
    cfg=io.Config(seed=seed,batch=N,ticks=TICKS,stage=stage,lr=.001,horizon=250,device="cpu")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(checkpoint=a.checkpoint,digest=fp(a.checkpoint),device="cpu",
          sources=src,at=now(),first=1,last=250,config=asdict(cfg),minibatch=MINI,seed=seed,
          teacher="training displacement and movement",dimensions=net.dimensions(net.initial(1)),usd=0,os_input=False))
    samples,state,task,raw=collect(net,seed,folder)
    start=metrics(net,samples)
    assert len(samples[0])==N*TICKS*8
    print("before",start,raw,flush=True)
    opt=torch.optim.Adam(net.align.parameters(),lr=cfg.lr,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    x,target,move,weight,r=samples
    # All observed near states are included. Weight the annulus of uncertainty
    # without consulting any development layouts.
    priority=1.+3.*weight
    for j in range(1,251):
        idx=torch.randint(0,len(x),(MINI,))
        opt.zero_grad(set_to_none=True)
        velocity,control=net.correct(x[idx])
        loc=((velocity-target[idx])/GAIN).square().sum(1)
        binary=F.binary_cross_entropy_with_logits(control,move[idx],reduction="none")
        loss=((loc+binary)*priority[idx]).mean()
        loss.backward()
        clip=torch.nn.utils.clip_grad_norm_(net.align.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if j in (1,10,25,50,75,100,150,200,250):
            ck.log(folder/"steps.jsonl",dict(step=j,loss=float(loss.detach()),grad=float(clip),
                                         practise=metrics(net,samples)))
    final=metrics(net,samples)
    for k,value in base.state_dict().items():
        assert torch.equal(value,net.state_dict()[k]),k
    assert ck.position(cfg,250)==TICKS*8
    info=dict(parent=a.checkpoint,digest=fp(a.checkpoint),before=start,after=final,
              patterns=len(x),observations_reused=True,raw=raw)
    pt=ck.reference(ck.save(folder,net,opt,sched,state,task,cfg,250,src,info))
    tested,record=assembly.load(pt,"cpu")
    assert ck.differences(net.state_dict(),tested.state_dict())==0.
    assert ck.differences(state,record["ctx"])==ck.differences(task,record["scene"])==0.
    assert ck.differences(opt.state_dict(),record["optimizer"])==0.
    assert ck.differences(sched.state_dict(),record["scheduler"])==0.
    ck.record(folder/"motion_fit.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              seed=seed,updates=250,samples=len(x),per_stream=TICKS*8,layouts=N*8,usd=0,
              coefficients=sum(t.numel() for t in net.align.parameters()),elapsed=time.perf_counter()-then))
    print(pt,final,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    fit(cli.parse_args())
