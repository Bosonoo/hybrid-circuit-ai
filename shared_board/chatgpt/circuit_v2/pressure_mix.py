"""Same pressure fit as rehearse.fit, with an explicit per-table mix.

The pressure mixture is the only intervention. The saved phase carries
the true shares and checks the pulse-specific sources on resumption.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from dataclasses import asdict
import time

import torch

from pulse import Pulse
from pulse_fit import Bench,load,objective,practice,replay
import checkpoint as ck
import contract as io
from interleave import transform
from linger import panel
from rehearse import parse,collect,random_rows,unpack
from trainer import now


def train(args,cls=Pulse,loss=objective,lr=.003,make=practice,draw=random_rows,
          decode=panel,groups=8,start_block=0,schedule_shares=(0.,.5,.5,.5),
          check=replay,loader=load,loop_cls=Bench,optimizer=None):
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
                     "sensor.py","buttons.py","clocked.py","contract.py","pulse.py","pulse_fit.py","linger.py",Path(sys.argv[0]).name}:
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
        sources=source,at=now(),first=begin+1,last=args.until,groups=groups,replay=1024,phase=start_block,shares=list(schedule_shares),
        dimensions=net.dimensions(net.initial(1)),stamp=cfg.stamp(),usd=0))
    t0=time.perf_counter()
    timing=[]
    for k in range(begin//250,args.until//250):
        block=k+start_block
        collected,state,task,stats=collect(net,seed,dev,state,block,batch=cfg.batch,ticks=cfg.ticks,
                  groups=groups,make=make,fraction=schedule_shares[k],check=check,loop_cls=loop_cls)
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


if __name__=="__main__":
    args=parse(("mix",))
    if args.verb not in ("train","resume"):
        raise ValueError("Use linger.py to evaluate")
    train(args)
