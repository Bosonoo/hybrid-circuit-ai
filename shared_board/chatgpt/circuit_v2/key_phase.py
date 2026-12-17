"""Learn an idle-key current during physical modifier transitions.

The conductance is a learned coefficient, always active inside key_logits.
All traces, labels and table collection below are training-only.
"""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import time

import torch
import torch.nn.functional as F

import assembly
import checkpoint as ck
import contract as io
import echo_world as e
import paper_window as w
from runtime import copy
from tile_eye import Tiled
from trainer import now


ORIGIN=9330019


class ModifierContact:
    def __init__(self,seed):
        super().__init__(seed)
        self.phase_gain=torch.nn.Parameter(torch.zeros(()))
        self.record_phase=False

    def key_logits(self,v,t):
        raw=super().key_logits(v,t)
        old=t[...,193]*.25
        shift=raw[...,io.K+1].sigmoid()
        change=(old-shift).square()
        if self.record_phase:
            odds=raw[...,1:io.K+1].logsumexp(-1)-raw[...,0]
            self.sample_phase=torch.stack((odds,change),-1)
        idle=raw[...,0]+self.phase_gain*change
        return torch.cat((idle[...,None],raw[...,1:]),-1)


class Phased(ModifierContact,Tiled):
    pass


@torch.no_grad()
def table(net,device):
    pad=w.Pad(device)
    state=None
    records=[]
    info=[]
    net.record_phase=True
    for i in range(8):
        task=e.make(pad,ORIGIN+1007*i,0,"learned")
        bench=e.Bench(net,pad,task)
        copy(bench.state,e.start(net,task,state))
        rows=[]
        for _ in range(6):
            _,allowed,_=bench.observe()
            key,shift=pad.labels(bench.state,allowed,task.copies[:,0])
            # Bench uses the model's own unmodified applied action.
            trace=bench.step()
            sample=net.sample_phase.clone()
            records.append(torch.cat((sample,(key>0).float()[:,None]),-1))
            rows.append(trace)
        state=io.detach(bench.state,True)
        info.append(e.grade(task,state,torch.stack(rows,1)))
    net.record_phase=False
    del net.sample_phase
    return torch.cat(records),state,task,info


def score(net,x):
    base,change,hit=x.unbind(1)
    y=base-net.phase_gain*change
    loss=F.binary_cross_entropy_with_logits(y,hit)+1.e-7*net.phase_gain.square()
    return loss,dict(phase=float(net.phase_gain.detach()),loss=float(loss.detach()),
                  missed=int(((y<0.)&(hit>0.)).sum()),
                  excess=int(((y>=0.)&(hit==0.)).sum()),samples=len(base))


def train(a,cls=Phased,parent=Tiled,stage="rehearse_phase"):
    if a.device!="cpu":
        raise ValueError("This recording path uses deterministic CPU operation")
    base,source=assembly.load(a.checkpoint,a.device)
    assert type(base) is parent
    seed=base.core.seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    net=cls(seed).eval().to(a.device)
    missing=net.load_state_dict(base.state_dict(),strict=False)
    assert missing.missing_keys==["phase_gain"] and not missing.unexpected_keys
    net.core.refresh()
    net.requires_grad_(False)
    net.phase_gain.requires_grad_(True)
    cfg=io.Config(seed=seed,batch=128,ticks=6,stage=stage,horizon=250,lr=.2,device=a.device)
    src=ck.source()
    ck.record(folder/"settings.json",dict(seed=seed,stage=stage,first=1,last=250,origin=ORIGIN,
           device=a.device,checkpoint=a.checkpoint,sources=src,at=now(),os_input=False,usd=0,
           dimensions=net.dimensions(net.initial(1))))
    start=time.perf_counter()
    x,state,task,info=table(net,a.device)
    assert x.shape==(8*6*128,3)
    pre=time.perf_counter()-start
    opt=torch.optim.Adam([net.phase_gain],lr=cfg.lr,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    before=score(net,x)[1]
    for step in range(1,251):
        loss,m=score(net,x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([net.phase_gain],1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            net.phase_gain.clamp_(0.,40.)
        sched.step()
        if step in (1,10,25,50,100,150,200,250):
            ck.log(folder/"steps.jsonl",dict(step=step,**m,grad=float(norm),
                       updated=float(net.phase_gain.detach())))
    after=score(net,x)[1]
    dest=ck.save(folder,net,opt,sched,state._asdict(),task._asdict(),cfg,250,src,
             dict(parent=a.checkpoint,before=before,after=after,lessons=info))
    pt=ck.reference(dest)
    check,d=assembly.load(pt,a.device)
    assert ck.differences(check.state_dict(),net.state_dict())==0
    assert ck.differences(d["ctx"],state._asdict())==0
    ck.record(folder/"summary.json",dict(through=250,elapsed=time.perf_counter()-start,checkpoint=pt,
             before=before,after=after,seed=seed,lessons=info,stream_ticks=48,steps=250,
             seconds_recording=pre,verified=True,usd=0))
    print(pt,before,after,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--checkpoint",required=True)
    train(p.parse_args())
