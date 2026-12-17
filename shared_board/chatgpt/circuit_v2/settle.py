"""V2SETTLE. Test a frozen change in the proximity transfer function.

PulseEye copied with only the exponent changed. Avoid modifying its source
because the existing training snapshots use file integrity checks.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import assembly
from batch_pressure import Damped
import checkpoint as ck
import contract as io
import linger
from page import PageEye
from pulse import Pulse,TRACE
from trainer import now


class SettleEye(PageEye):
    def start(self,n):
        v=super().start(n)
        return v._replace(activity=F.pad(v.activity,(0,TRACE)))

    def sample(self,obs,prev):
        p,v=super().sample(obs,prev._replace(activity=prev.activity[:,:6]))
        old=prev.activity[:,6:]
        patch=old[:,:64]
        last,grip,wear,recovery,steady=old[:,64:].unbind(1)
        cue=p.local[:,5,0].flatten(1)
        same=(-(cue-patch).square().mean(1)*100000.).exp()
        down=obs.buttons[:,0]
        release=last*(1.-down)
        # Short-term synaptic depression at aligned current. A second
        # release consumes half the remaining conductance, not a token.
        wear=same*(wear+.5*release*(1.-wear))
        recovery=same*(release+(1.-release)*.65*recovery)
        grip=down*(.65*grip+.35)
        r=(obs.cursor-v.centre).norm(dim=1)
        speed=obs.displacement.norm(dim=1)
        near=(1.+(r/1.35).clamp_max(10.).pow(32)).reciprocal()
        slow=(1.+(speed/.30).pow(8)).reciprocal()
        light=(v.strength/.008).clamp(0.,1.)*obs.fresh.float()
        calm=near*slow*light
        steady=calm*(.75*steady+.25)
        trace=torch.stack((down,grip,wear,recovery,steady),1)
        now=torch.cat((v.activity,cue,trace),1)
        # Simple multiplicative contacts. No role or lesson is an input.
        extra=torch.stack((torch.ones_like(down),down,grip,wear,wear.square(),recovery,
                    calm,steady,steady.square(),down*steady,down*calm,grip*steady,
                    slow,near,light,p.optical[:,23],obs.fresh.float(),down*wear,
                    down*recovery,wear*steady),1)
        return p._replace(optical=torch.cat((p.optical,extra),1)),v._replace(activity=now)

class Settled(Pulse):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=SettleEye()


def freeze(item,name,cls=Settled,stage="pulse_settle",parent=Pulse,
           title="proximity exponent 32"):
    base,d=assembly.load(item,"cpu")
    assert type(base) is parent and d["config"]["stage"].startswith("pulse_")
    seed=base.core.seed
    net=cls(seed).eval()
    net.load_state_dict(base.state_dict(),strict=True)
    net.core.refresh()
    folder=ck.private(name)
    folder.mkdir(exist_ok=False)
    cfg=replace(io.Config(**d["config"]),stage=stage,device="cpu")
    opt=Damped(net.unlock())
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    opt.load_state_dict(d["optimizer"])
    schedule.load_state_dict(d["scheduler"])
    stamp=dict(seed=seed,stage=stage,updates=0,step=d["step"],at=now(),sources=ck.source(),
               parent=ck.reference(ck.locate(item)),dimensions=net.dimensions(net.initial(1)),
               fit=dict(learned=0,active=title),usd=0)
    dest=ck.save(folder,net,opt,schedule,d["ctx"],d["scene"],cfg,d["step"],stamp["sources"],
                 dict(fit=stamp["fit"],parent_rng=d["random"]))
    pt=ck.reference(dest)
    restored,saved=assembly.load(pt,"cpu")
    for k in ("model","ctx","scene","scheduler","optimizer","stream_position"):
        assert ck.differences(saved[k],d[k])==0
    ck.record(folder/"calibration.json",dict(**stamp,checkpoint=pt,verified=True))
    print(pt,title,flush=True)
    return restored,pt


def run(net,item,args):
    dst=ck.private(args.name)
    if not dst.exists():
        dst.mkdir(exist_ok=False)
    ck.record(dst/"settings.json",dict(seed=net.core.seed,checkpoint=item,arm=args.verb,
              tests=args.tests,device=args.device,sources=ck.source(),os_input=False,usd=0))
    net.eval().to(args.device)
    for key in args.tests:
        linger.panel(net,args.device,dst/("panel_"+key+".json"),full=key!="short",
                     new=key=="extra",origin=7360033 if key=="fresh" else None)


def cli():
    p=argparse.ArgumentParser()
    p.add_argument("verb",choices=("freeze","check"))
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--tests",choices=("short","full","extra","fresh"),nargs="*",
                   default=("short","full","extra","fresh"))
    return p.parse_args()


if __name__=="__main__":
    a=cli()
    if a.verb=="freeze":
        net,pt=freeze(a.checkpoint,a.name)
    else:
        pt=a.checkpoint
        net,_=assembly.load(pt,a.device)
        ck.private(a.name).mkdir(exist_ok=False)
    run(net,pt,a)
