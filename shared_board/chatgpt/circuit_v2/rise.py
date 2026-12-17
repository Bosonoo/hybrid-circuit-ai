"""Train a physical onset conductance from the existing readiness voltage.

A two-parameter direction inside the circuit. When the left button is
already down this contact has no effect. There is no host action here.
"""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F

from actuator import FEATURES
import assembly
import checkpoint as ck
import coincidence
import contract as io
from pulse_fit import practice
import scope_pressure as scope
import surface as ui
from trainer import now


class Onset:
    def __init__(self,seed):
        super().__init__(seed)
        self.threshold=torch.nn.Parameter(torch.tensor([12.,-6.]))

    def response(self,charge):
        return self.threshold[0]*charge+self.threshold[1]

    def contact(self,top,cues):
        base=super().contact(top,cues)
        extra=cues[...,FEATURES:]
        held=extra[...,1:2]
        ready=extra[...,7:8]
        conduct=held+(1.-held)*self.response(ready).sigmoid()
        logit=torch.logit(conduct*base[...,:1].sigmoid(),eps=1.e-7)
        return torch.cat((logit,base[...,1:]),-1)


class Rise(Onset,coincidence.Coincident):
    pass


@torch.no_grad()
def collect(net,device):
    state=loop=None
    samples=[]
    for j in range(8):
        task=practice(net.core.seed,17,j,64,device)
        if loop is None:
            loop=scope.Monitor(net,task)
        before=ui.start(net,task,state)
        records=loop.run(task,before,128)
        was=torch.cat((before.body.buttons[:,:1],records.real[:,:-1]),1).bool()
        mask=(~records.disallowed.bool())&~was
        ready=records.loc[:,:,scope.FIELDS.index("steady")]
        target=(records.steady>=4).float()
        samples.append(torch.stack((ready,target),-1)[mask])
        state=io.detach(loop.state,True)
    return torch.cat(samples),state,task


def check(net,data):
    with torch.no_grad():
        label=data[:,1]>.5
        score=net.response(data[:,0])
        return dict(n=len(data),stable=int(label.sum()),
          missed=int((label&(score<0)).sum()),false=int((~label&(score>=0)).sum()),
          slope=float(net.threshold[0]),bias=float(net.threshold[1]),
          threshold=float(-net.threshold[1]/net.threshold[0]))


def fit(a):
    old,d=assembly.load(a.checkpoint,a.device)
    assert type(old) is coincidence.Coincident
    seed=old.core.seed
    net=Rise(seed)
    m=net.load_state_dict(old.state_dict(),strict=False)
    assert not m.unexpected_keys and m.missing_keys==["threshold"]
    net.core.refresh()
    net.requires_grad_(False)
    net.threshold.requires_grad_(True)
    net.eval().to(a.device)
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    src=ck.source()
    cfg=io.Config(seed=seed,batch=64,ticks=128,stage="rehearse_rise",
                  horizon=250,device=a.device,lr=.08)
    ck.record(out/"settings.json",dict(seed=seed,stage=cfg.stage,checkpoint=a.checkpoint,
              sources=src,at=now(),practice=17,device=a.device,dimensions=net.dimensions(net.initial(1)),
              os_input=False,usd=0))
    start=time.perf_counter()
    table,state,scene=collect(old,a.device)
    recorded=time.perf_counter()-start
    initial=check(net,table)
    assert 0<initial["stable"]<initial["n"]
    pos=table[:,1]
    # Total contribution of steady and unsteady samples is equal.
    wt=pos/pos.sum()+(1.-pos)/(1.-pos).sum()
    opt=torch.optim.Adam([net.threshold],lr=cfg.lr,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    for step in range(1,251):
        opt.zero_grad(set_to_none=True)
        logit=net.response(table[:,0])
        loss=.5*(F.binary_cross_entropy_with_logits(logit,pos,reduction="none")*wt).sum()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([net.threshold],1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1,10,25,50,100,150,200,250):
            ck.log(out/"steps.jsonl",dict(step=step,loss=float(loss.detach()),grad=float(norm),
                                        **check(net,table)))
    final=check(net,table)
    pt=ck.reference(ck.save(out,net,opt,sched,state._asdict(),scene._asdict(),cfg,250,src,
             dict(parent=a.checkpoint,before=initial,after=final)))
    restored,snapshot=assembly.load(pt,"cpu")
    assert ck.differences(restored.state_dict(),snapshot["model"])==0
    assert ck.differences(net.cpu().state_dict(),snapshot["model"])==0
    ck.record(out/"summary.json",dict(seed=seed,through=250,step=250,checkpoint=pt,
             rise=True,seconds_recording=recorded,elapsed=time.perf_counter()-start,
             before=initial,after=final,verified=True,usd=0))
    print(pt,initial,final,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",default="cuda")
    fit(cli.parse_args())
