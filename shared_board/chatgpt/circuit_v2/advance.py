"""Continue an electrode fit on its own trajectory in 1,000-update blocks."""
import os
import sys
from pathlib import Path
import argparse
import dataclasses
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import contract as io
from interleave import transform
from rehearse import collect,unpack,random_rows,objective
from readiness import balanced
from action_eval import panel
from trainer import now


def main(a):
    net,d=assembly.load(a.checkpoint,a.device)
    cfg=io.Config(**d["config"])
    assert cfg.stage.startswith("rehearse_") and cfg.device==a.device and cfg.ticks==128 and cfg.batch==64
    prior=d["step"]
    micro=250
    assert prior>=1000 and prior%micro==0
    last=a.until or (prior//1000+1)*1000
    if last%250 or last<=prior or last-prior>1000:
        raise ValueError("Use a forward interval of up to 1,000 in units of 250.")
    files=ck.source()
    needs=["surface.py","clocked.py","sensor.py","actuator.py","terminal.py","rehearse.py",
           "action_eval.py","core.py","contract.py","buttons.py"]
    if a.loss=="balanced":
        needs.append("readiness.py")
    if prior>1000:
        needs.append("advance.py")
        assert d["traces"]["loss"]==a.loss
    for filename in needs:
        if files[filename]!=d["sources"][filename]:
            raise ValueError("Changed training dependency "+filename)
    objective_fn=balanced if a.loss=="balanced" else objective
    params=net.unlock()
    opt=torch.optim.Adam(params,lr=cfg.lr,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:1.)
    opt.load_state_dict(d["optimizer"])
    sched.load_state_dict(d["scheduler"])
    ctx=transform(d["ctx"],lambda x:x.to(cfg.device))
    ck.restore(d["random"],cfg.device)
    start_tick=ck.position(cfg,prior)
    assert d["stream_position"]==(start_tick if d.get("position_schema")==2 else prior*cfg.ticks)
    cfg=dataclasses.replace(cfg,horizon=max(cfg.horizon,(last+999)//1000*1000))
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    ck.record(dest/"settings.json",dict(utc=now(),parent=ck.reference(ck.locate(a.checkpoint)),first=prior+1,
          last=last,loss=a.loss,stamp=cfg.stamp(),config=dataclasses.asdict(cfg),sources=files,
          start_simulated_tick=start_tick,groups=8,examples=1024,own=1.,initial_pressed=int(ctx.body.buttons.sum()),usd=0))
    begin=time.perf_counter()
    segments=[]
    for i in range(prior,last,250):
        table,ctx,task,z=collect(net,cfg.seed,cfg.device,ctx,i//250,fraction=1.)
        t0=time.perf_counter()
        print(now(),a.name,"starting",i+1,z,flush=True)
        for u in range(i+1,i+251):
            torch.manual_seed(8000000+cfg.seed+10*u)
            p,y=unpack(random_rows(table,1024))
            opt.zero_grad(set_to_none=True)
            cost,values,pred=objective_fn(net,p,y,None)
            cost.backward()
            g=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            row=dict(loss=cost,grad=g,**values,press=(pred>=.65).float().mean(),positive=y.level.mean())
            measures=dict(zip(row,torch.stack([x.detach() for x in row.values()]).tolist()))
            ck.log(dest/"steps.jsonl",dict(step=u,**measures))
        z["training"]=time.perf_counter()-t0
        del table
        fp=ck.save(dest,net,opt,sched,ctx,task,cfg,u,files,{"loss":a.loss})
        ck.record(dest/f"segment_{u}.json",z)
        panel(net,a.device,dest/f"panel_{u}.json")
        segments.append(z)
    sec=sum(x["training"]+x["elapsed"] for x in segments)
    ticks=sum(x["stream_ticks"] for x in segments)
    report=dict(from_step=prior+1,through=last,ticks=ticks,seconds=sec,rate=ticks/sec,
                wall=time.perf_counter()-begin,checkpoint=ck.reference(fp),usd=0)
    ck.record(dest/"summary.json",report)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--loss",required=True,choices=("original","balanced"))
    p.add_argument("--until",type=int)
    p.add_argument("--device",default="cuda")
    main(p.parse_args())
