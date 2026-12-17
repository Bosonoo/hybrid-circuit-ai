"""Fit the existing pressure electrodes to online, refreshed voltage samples.

A rehearsal table has no life beyond its block of 250 updates. Checkpoints
are at exact refresh boundaries. No table is needed to test or resume.
"""
import argparse
import os
from pathlib import Path
import sys
import time
from dataclasses import asdict

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import contract as io
import terminal
import surface as ui
from sensor import Packet
import checkpoint as ck
from buttons import objective
from interleave import transform
from trainer import now
from action_eval import Loop,panel
from fit_contact import test


class Rectified(terminal.Terminal):
    """One optical factor only. Keep all voltages, weights and labels."""
    def contact(self,top,cues):
        return super().contact(top,torch.cat((cues[...,:64].abs(),cues[...,64:]),-1))


ARMS={"signed":terminal.Terminal,"rectified":Rectified}


def parse(arms=ARMS):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("verb",choices=("train","evaluate","resume","check"))
    p.add_argument("--arm",choices=tuple(arms),required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--warm")
    p.add_argument("--checkpoint")
    p.add_argument("--device",default="cuda")
    p.add_argument("--until",type=int,choices=(250,500,750,1000),default=1000)
    p.add_argument("--full",action="store_true")
    p.add_argument("--new",action="store_true")
    p.add_argument("--shuffle",action="store_true")
    p.add_argument("--disconnect",action="store_true")
    args=p.parse_args()
    if bool(args.warm)==bool(args.checkpoint) or (args.verb=="train" and not args.warm) or (args.verb=="resume" and not args.checkpoint):
        p.error("Choose an initial --warm or a --checkpoint consistent with the verb")
    return args


def world_for(seed,block,j,n,device):
    index=2201001+seed+10000*block+10*j
    return ui.make(index,ui.practice(n,index+11001),device)


@torch.no_grad()
def collect(net,seed,device,state,block,batch=64,ticks=128,groups=8,make=world_for,
            fraction=None,check=None,loop_cls=Loop):
    # Each group represents the same live streams in a new scene.
    if fraction is None:
        fraction=(0.,.5,.8,1.)[block%4]
    loop=None
    tables=[]
    worst=0.
    start=time.perf_counter()
    train_on=0
    proposed=0
    actual=0
    for j in range(groups):
        task=make(seed,block,j,batch,device)
        if loop is None:
            loop=loop_cls(net,task)
        initial=ui.start(net,task,state)
        order=np.random.default_rng(450001+seed+1000*block+10*j).permutation(batch)
        control=torch.as_tensor(order<round(fraction*batch),device=device)
        p,y,rec=loop.run(task,initial,ticks,True,control)
        state=io.detach(loop.state,True)
        if check is None:
            recomputed=net.sequence(p,initial.live.charges)[1][...,0].sigmoid()
        else:
            recomputed=check(net,p,initial)
        worst=max(worst,float((recomputed-rec[0]).abs().max()))
        if not worst<=1.e-4:
            raise ArithmeticError("Response cannot be replayed safely")
        tables.append(torch.cat((p.optical,torch.stack(y,-1)),-1).flatten(0,1))
        train_on+=int(y.level.sum())
        proposed+=int(rec[1].sum())
        actual+=int(rec[2].sum())
    stats=dict(proposed=proposed,actual=actual,positive=train_on,stream_ticks=batch*groups*ticks,
               controlled=fraction,recompute=worst,elapsed=time.perf_counter()-start,
               held_end=int(state.body.buttons[:,0].sum()))
    return torch.cat(tables,0),state,task,stats


def unpack(table):
    n=len(ui.Label._fields)
    y=ui.Label(*table[:,-n:].unbind(-1))
    x=table[:,:-n]
    # There is no use of new light during cached learning. Only measured
    # instantaneous cues, recurrent top voltages and practice targets.
    return Packet(None,x,None),y


def random_rows(table,count):
    return table[torch.randint(len(table),(count,),device=table.device)]


def fit(args,cls,loss=objective,lr=.0003,make=world_for,draw=random_rows,decode=panel,
        groups=8,start_block=0,frac=None,check=None,loader=terminal.load,loop_cls=Loop,
        optimizer=None):
    item=args.checkpoint or args.warm
    dev=args.device
    net,d=loader(item,dev,cls)
    seed=net.core.seed
    cfg=io.Config(seed=seed,batch=64,ticks=128,stage="rehearse_"+args.arm,horizon=1000,lr=lr,device=dev)
    net.eval()
    weights=net.unlock()
    opt=(optimizer or torch.optim.Adam)(weights,lr=lr,foreach=False)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:1.)
    source=ck.source()
    begin=0
    state=None
    if args.checkpoint:
        assert d["stamp"]==cfg.stamp()
        for name in {"actuator.py","surface.py","terminal.py","rehearse.py","action_eval.py","core.py",
                     "sensor.py","buttons.py","clocked.py","contract.py",Path(sys.argv[0]).name}:
            if source[name]!=d["sources"][name]:
                raise ValueError("Changed training code in "+name)
        begin=d["step"]
        assert begin%250==0
        state=transform(d["ctx"],lambda z:z.to(dev))
        opt.load_state_dict(d["optimizer"])
        schedule.load_state_dict(d["scheduler"])
        ck.restore(d["random"],dev)
    assert begin<args.until<=cfg.horizon
    out=ck.private(args.name)
    out.mkdir(parents=True,exist_ok=False)
    ck.record(out/"settings.json",dict(parent=ck.reference(ck.locate(item)),config=asdict(cfg),
        sources=source,at=now(),first=begin+1,last=args.until,groups=groups,replay=1024,phase=start_block,
        dimensions=net.dimensions(net.initial(1)),stamp=cfg.stamp(),usd=0))
    t0=time.perf_counter()
    timing=[]
    for k in range(begin//250,args.until//250):
        block=k+start_block
        collected,state,task,stats=collect(net,seed,dev,state,block,batch=cfg.batch,ticks=cfg.ticks,
                  groups=groups,make=make,fraction=frac,check=check,loop_cls=loop_cls)
        timing.append(stats)
        print(now(),args.name,block,"recorded",stats,flush=True)
        start=time.perf_counter()
        for u in range(k*250+1,k*250+251):
            torch.manual_seed(8000000+seed+10000*start_block+10*u)
            samples=draw(collected,1024)
            packet,labels=unpack(samples)
            opt.zero_grad(set_to_none=True)
            cost,components,pred=loss(net,packet,labels,None)
            cost.backward()
            gn=torch.nn.utils.clip_grad_norm_(weights,1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            values=dict(loss=cost,grad=gn,**components,positive=labels.level.mean(),
                        press=(pred>=.65).float().mean())
            stats_row=dict(zip(values,torch.stack([x.detach() for x in values.values()]).tolist()))
            ck.log(out/"steps.jsonl",dict(step=u,**stats_row))
        del collected
        stats["training"]=time.perf_counter()-start
        path=ck.save(out,net,opt,schedule,state,task,cfg,u,source,{})
        print(now(),args.name,u,"loss %.4f"%float(cost.detach()),flush=True)
        decode(net,dev,out/f"panel_{u}.json")
        ck.record(out/f"segment_{u}.json",stats)
    sec=sum(x["elapsed"]+x["training"] for x in timing)
    ticks=sum(x["stream_ticks"] for x in timing)
    report=dict(from_step=begin+1,through=args.until,ticks=ticks,seconds=sec,rate=ticks/sec,
                wall=time.perf_counter()-t0,checkpoint=ck.reference(path),usd=0)
    ck.record(out/"summary.json",report)
    print(report,flush=True)


def go(arms=ARMS,**kwargs):
    args=parse(arms)
    cls=arms[args.arm]
    if args.verb in ("train","resume"):
        fit(args,cls,**kwargs)
    else:
        if args.checkpoint:
            assert terminal.read(args.checkpoint)["config"]["stage"]=="rehearse_"+args.arm
        test(args,cls,kwargs.get("decode",panel))


if __name__=="__main__":
    go()
