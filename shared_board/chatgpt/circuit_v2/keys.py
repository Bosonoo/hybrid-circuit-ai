"""K0. Supervise the existing US output electrodes only from actual practice.

There is no OS access in this runner. The renderer is a distinct object
and grading never provides a key, action, letter or state to the policy.
"""
import argparse
import os
from pathlib import Path
import sys
import time
import dataclasses
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

import torch
import keyworld as w
import ktask as k
from keystroke import Writer
from aperture import Aperture
import assembly
import checkpoint as ck
import contract as io
from interleave import transform
from trainer import now


def build(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    seed=d["config"]["seed"]
    ck.initialise(seed)
    if type(parent) is Aperture:
        if a.verb=="resume":
            raise ValueError("A key electrode checkpoint is required")
        model=Writer(seed).start_from_hand(d)
        cfg=io.Config(seed=seed,batch=64,ticks=128,stage="rehearse_typing",horizon=1000,
                      lr=.003,device=a.device)
        done=0
    else:
        assert isinstance(parent,Writer) and a.verb!="train"
        model=parent
        cfg=io.Config(**d["config"])
        done=d["step"]
    return model.eval().to(a.device),cfg,done,d


def go(a):
    started=time.perf_counter()
    net,cfg,done,d=build(a)
    device=a.device
    deck=w.Deck(device)
    params=net.learn_keys()
    source=ck.source()
    state=None
    if a.verb=="resume":
        assert done%250==0 and done<a.until and cfg.device==device
        for m in ("keystroke","keyworld","ktask","keys"):
            assert source[m+".py"]==d["sources"][m+".py"]
        state=transform(w.Desk(**d["ctx"]),lambda x:x.to(device))
        assert d["stream_position"]==ck.position(cfg,done)
    path=ck.private(a.name)
    path.mkdir(exist_ok=False)
    settings=dict(seed=cfg.seed,config=dataclasses.asdict(cfg),origin=a.origin,at=now(),
             checkpoint=ck.reference(ck.locate(a.checkpoint)),sources=source,
             args=vars(a)|{"checkpoint":ck.reference(ck.locate(a.checkpoint))},
             first=done+1,last=a.until,stage=cfg.stage,os_input=False,
             atlas=deck.info,dimensions=net.dimensions(net.initial(1)),usd=0.)
    ck.record(path/"settings.json",settings)
    if a.verb=="evaluate":
        if a.cut=="top":
            net.detach_top=True
        if a.cut=="glyph":
            net.glyph_cut=True
        if a.cut=="focus":
            net.focus_cut=True
        for kind in a.tests:
            k.evaluate(net,deck,path,a.origin,kind)
        return
    opt=torch.optim.Adam(params,lr=cfg.lr,foreach=False)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:1.)
    if done:
        opt.load_state_dict(d["optimizer"])
        schedule.load_state_dict(d["scheduler"])
        ck.restore(d["random"],device)
    else:
        k.evaluate(net,deck,path,k.ORIGINS[0],name="keys_000000")
    last=[]
    start=done+1
    for block in range(done//250,a.until//250):
        x,state,task,info=k.collect(net,deck,state,block,cfg)
        ck.log(path/"exposure.jsonl",info)
        print(now(),a.name,"table",block,info,flush=True)
        begin=time.perf_counter()
        for j in range(250):
            u=250*block+j+1
            batch=x[torch.randint(len(x),(1024,),device=device)]
            logits=net.key_logits(batch[:,:404],batch[:,404:-2])
            loss,metrics=k.supervised(logits,batch[:,-2:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if j in (0,9,49,99,149,199,249):
                row=dict(step=u,loss=float(loss.detach()),norm=float(grad),
                     seconds=(time.perf_counter()-begin)/(1+j),
                     **{n:float(v.detach()) for n,v in metrics.items()})
                ck.log(path/"steps.jsonl",row)
        del x
        step=ck.save(path,net,opt,schedule,state._asdict(),task._asdict(),cfg,u,source,{})
        score=k.evaluate(net,deck,path,k.ORIGINS[0],name=f"keys_{u:06}")
        last.append(score["pass"])
        print(now(),a.name,u,"loss",row["loss"],flush=True)
    ck.record(path/"summary.json",dict(seed=cfg.seed,first=start,last=u,checkpoint=ck.reference(step),
              elapsed=time.perf_counter()-started,wins=last,usd=0.,through=u))


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("verb",choices=("train","resume","evaluate"))
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    p.add_argument("--until",type=int,default=1000,choices=(250,500,750,1000))
    p.add_argument("--origin",type=int,default=k.ORIGINS[1],choices=k.ORIGINS)
    p.add_argument("--tests",nargs="+",choices=k.KINDS,default=["standard"])
    p.add_argument("--cut",choices=("top","glyph","focus"))
    return p.parse_args()


if __name__=="__main__":
    go(parse())
