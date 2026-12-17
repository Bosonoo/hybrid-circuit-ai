"""Fit the existing 181 strain coefficients to each full practice table.

No labels enter a deployed circuit. This optimizer uses the derivatives of
pulse_fit.objective on the same logged practice voltages. No warm-start
snapshot is treated as a new update. One table contains eight 128-beat
groups for each lane, and eight attempted Newton steps on the table.
"""
import argparse
from dataclasses import asdict
import sys
from pathlib import Path
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
import checkpoint as ck
import contract as io
import linger
from interleave import transform
from pulse import Pulse
import pulse_fit as training
import rehearse
from trainer import now


SHARES=(0.,.5,.5,.5)
PENALTY=1.e-5
GROUPS=8


def weights(t):
    rows=(t.level,1.-t.level,t.edge*t.level,t.edge*(1.-t.level),t.stop,
          (1.-t.stop)*(1.-t.level)*(1.-t.edge),t.level*(1.-t.edge))
    return sum(y/y.sum().clamp_min(1.) for y in rows)


def table_params(table):
    packet,t=rehearse.unpack(table)
    x=packet.optical
    return x[:,0].contiguous(),(x[:,1:]*8.).contiguous(),t.level.contiguous(),weights(t).contiguous()


class Damped(torch.optim.Optimizer):
    """Analytic float32 curvature with small float64 CPU linear solves."""
    def __init__(self,params,lr=1.,penalty=PENALTY):
        super().__init__(params,dict(lr=lr,penalty=penalty))

    @torch.no_grad()
    def step(self,data):
        a,x,y,balance=data
        group=self.param_groups[0]
        p,=group["params"]
        l2=group["penalty"]
        w=p.flatten()
        logits=a+x @ w
        prob=logits.sigmoid()
        error=(prob-y)*balance
        curv=prob*(1.-prob)*balance
        grad=x.T @ error+l2*w
        mat=x.T @ (curv[:,None]*x)
        m=mat.detach().cpu().double()
        g=grad.detach().cpu().double()
        m=(m+m.T)*.5
        m.diagonal().add_(l2+1.e-6)
        direction=torch.linalg.solve(m,g).to(w)
        dz=x @ direction
        factors=torch.pow(.5,torch.arange(16,device=w.device,dtype=w.dtype))*group["lr"]
        # Count stalled steps, do not manufacture a change on a plateau.
        factors=F.pad(factors,(0,1))
        candidates=w[:,None]-direction[:,None]*factors
        scores=logits[:,None]-dz[:,None]*factors
        errors=F.binary_cross_entropy_with_logits(scores,y[:,None].expand_as(scores),reduction="none")
        values=balance @ errors+.5*l2*candidates.square().sum(0)
        if not torch.isfinite(values).all():
            raise ArithmeticError("non-finite practice objective")
        k=int(values.argmin())
        change=(w-candidates[:,k]).norm()
        rate=float(factors[k])
        info=self.state[p]
        info["iterations"]=info.get("iterations",0)+1
        info["accepted"]=info.get("accepted",0)+int(float(change)>0.)
        w.copy_(candidates[:,k])
        return dict(start=float(values[-1]),loss=float(values[k]),damping=rate,
                    norm=float(change),grad=float(g.norm()),accepted=info["accepted"])


def fit(args,cls=Pulse,stage="pulse_newton",loader=training.load,
        make=training.practice,bench=training.Bench,judge=linger.panel,
        shares=SHARES,extra_sources=(),phase=0):
    start=time.perf_counter()
    dev=args.device
    net,d=loader(args.checkpoint or args.warm,dev,cls)
    net.eval()
    seed=net.core.seed
    cfg=io.Config(seed=seed,batch=64,ticks=128,stage=stage,horizon=len(shares)*GROUPS,lr=1.,device=dev)
    opt=Damped(net.unlock())
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    src=ck.source()
    begin=0
    state=None
    if args.checkpoint:
        assert cfg.stamp()==d["stamp"]
        for f in ("pulse","pulse_fit","rehearse","surface","linger","core","sensor","clocked",
                  "contract","batch_pressure","page","shade","rail_core","actuator",*extra_sources):
            if src[f+".py"]!=d["sources"][f+".py"]:
                raise ValueError("Source changed for "+f)
        begin=d["step"]
        assert begin%GROUPS==0 and d["stream_position"]==begin*cfg.ticks
        state=transform(d["ctx"],lambda z:z.to(dev))
        opt.load_state_dict(d["optimizer"])
        sched.load_state_dict(d["scheduler"])
        ck.restore(d["random"],dev)
    assert begin<args.until<=cfg.horizon and args.until%GROUPS==0
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(config=asdict(cfg),stamp=cfg.stamp(),seed=seed,
        dimensions=net.dimensions(net.initial(1)),sources=src,at=now(),first=begin+1,last=args.until,
        optimizer="Newton",penalty=PENALTY,groups=GROUPS,shares=list(shares),phase=phase,
        parent=ck.reference(ck.locate(args.checkpoint or args.warm)),os_input=False,usd=0))
    total=0.
    ticks=0
    for k in range(begin//GROUPS,args.until//GROUPS):
        data,state,task,stats=rehearse.collect(net,seed,dev,state,k+phase,batch=cfg.batch,
            ticks=cfg.ticks,groups=GROUPS,make=make,fraction=shares[k],check=training.replay,loop_cls=bench)
        start_fit=time.perf_counter()
        t=table_params(data)
        with torch.no_grad():
            predictions=net.compute(rehearse.unpack(data)[0].optical).flatten()
            assert torch.allclose(predictions,t[0]+t[1] @ net.strain.weight.flatten(),rtol=1.e-5,atol=5.e-5)
        for i in range(GROUPS):
            u=k*GROUPS+i+1
            record=opt.step(t)
            sched.step()
            ck.log(out/"steps.jsonl",dict(step=u,**record))
        del data,t
        stats["training"]=time.perf_counter()-start_fit
        ticks+=stats["stream_ticks"]
        total+=stats["training"]+stats["elapsed"]
        dest=ck.save(out,net,opt,sched,state,task,cfg,u,src,dict(shares=list(shares),phase=phase))
        ck.record(out/f"segment_{u}.json",stats)
        print(args.name,u,record,flush=True)
        judge(net,dev,out/f"panel_{u}.json")
    summary=dict(from_step=begin+1,through=args.until,ticks=ticks,accepted=record["accepted"],
                 seconds=total,rate=ticks/total,wall=time.perf_counter()-start,checkpoint=ck.reference(dest),usd=0)
    ck.record(out/"summary.json",summary)
    print(summary,flush=True)


def cli():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--warm")
    g.add_argument("--checkpoint")
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--until",type=int,default=32)
    return p.parse_args()


if __name__=="__main__":
    fit(cli())
