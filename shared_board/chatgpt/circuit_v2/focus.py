"""K1. A learned focus contact on the same fourth-layer key terminal."""
import argparse
import dataclasses
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
import torch.nn.functional as F

from keystroke import Writer
import assembly
import keyworld as w
import ktask as k
import contract as io
import checkpoint as ck
from trainer import now


class Focus(Writer):
    def __init__(self,seed):
        super().__init__(seed)
        self.caret=nn.Parameter(torch.zeros(1,64),requires_grad=False)
        bias=torch.full_like(self.keyboard.bias,-5.)
        bias[0]=5.
        self.register_buffer("rest",bias,persistent=False)

    def alignment(self,t):
        v=t[...,:64]
        power=v.square().sum(-1,keepdim=True)
        return (F.linear(v,self.caret).square()/power.clamp_min(1.e-6)).clamp(0.,1.)

    def key_logits(self,v,t):
        x=super().key_logits(v,t)
        return self.rest+self.alignment(t).square()*(x-self.rest)


class Bipolar(Focus):
    """Leave the learned key contacts untouched, keep contrast for the aperture."""
    def currents(self,obs,p,st):
        t=super().currents(obs,p,st)
        v=p.local[:,5,0].flatten(1)
        sense=(v-v.mean(1,keepdim=True)).sign()
        return torch.cat((sense*t[:,:64],t[:,64:]),1)

    def key_logits(self,v,t):
        original=torch.cat((t[...,:64].abs(),t[...,64:]),-1)
        x=Writer.key_logits(self,v,original)
        return self.rest+self.alignment(t).square()*(x-self.rest)


@torch.no_grad()
def practice(net,deck):
    positive=[]
    for j in range(8):
        label=5100017+net.core.seed+j*10
        task=w.make(w.case_strings(label,64,practice=True),label,"standard","cpu")
        st=w.start(net,task)
        obs,_,eligible,_=deck.observe(task,st._replace(when=st.when+4))
        p,_=net.retina.sample(obs,st.live.retina)
        positive.append(net.currents(obs,p,st.live)[eligible,:64])
    return torch.cat(positive)


def savefit(net,d,folder,checkpoint,stage,stats):
    cfg=dataclasses.replace(io.Config(**d["config"]),stage=stage,device="cpu")
    opt=torch.optim.Adam(net.learn_keys(),lr=cfg.lr,foreach=False)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:1.)
    opt.load_state_dict(d["optimizer"])
    schedule.load_state_dict(d["scheduler"])
    stamp=dict(seed=cfg.seed,updates=0,stage=stage,step=d["step"],at=now(),sources=ck.source(),
               parent=ck.reference(ck.locate(checkpoint)),dimensions=net.dimensions(net.initial(1)),
               fit=stats,usd=0.)
    dest=ck.save(folder,net,opt,schedule,d["ctx"],d["scene"],cfg,d["step"],stamp["sources"],
                   dict(fit=stats,parent_rng=d["random"]))
    name=ck.reference(dest)
    restored,data=assembly.load(name,"cpu")
    assert ck.differences(net.state_dict(),restored.state_dict())==0
    assert ck.differences(data["ctx"],d["ctx"])==0
    ck.record(folder/"calibration.json",dict(**stamp,checkpoint=name,verified=True))
    print(name,stats,flush=True)
    return restored


def calibrate(name,checkpoint,device,bipolar=False):
    base,d=assembly.load(checkpoint,"cpu")
    assert type(base) is Writer
    net=(Bipolar if bipolar else Focus)(base.core.seed)
    delta=net.load_state_dict(base.state_dict(),strict=False)
    assert delta.missing_keys==["caret"] and not delta.unexpected_keys
    net.core.refresh()
    folder=ck.private(name)
    folder.mkdir(exist_ok=False)
    x=practice(net,w.Deck("cpu"))
    eig,vec=torch.linalg.eigh(x.double().T @ x.double())
    with torch.no_grad():
        net.caret.copy_(vec[:,-1:].T.float())
    fit=dict(positive=len(x),eigs=eig[-2:].tolist(),direction=64,min_fraction=float(net.alignment(x).min()))
    assert fit["min_fraction"]>.99999
    stage="rehearse_bipolar" if bipolar else "rehearse_focus"
    again=savefit(net,d,folder,checkpoint,stage,fit)
    k.evaluate(again.to(device),w.Deck(device),folder,k.ORIGINS[0],name=f"keys_{d['step']:06}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--bipolar",action="store_true")
    calibrate(**vars(p.parse_args()))
