"""V2BK. Three learned input directions on the existing switch contact.

This is a toy visual manifold, fitted from authorized example *light*
using one privileged training-time eligibility bit. There is no class
label, template bank, parser or separate recurrent state at deployment.
"""
import argparse
import sys
from pathlib import Path
import dataclasses
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sense_case import Resting,Rectified
from proximity import Wide
import joint
import assembly
import checkpoint as ck
import contract as io
import surface as ui
from trainer import now
import torch
from torch import nn
import torch.nn.functional as F


class Aperture(Resting):
    def __init__(self,seed):
        super().__init__(seed)
        self.axes=nn.Parameter(torch.zeros(3,64),requires_grad=False)

    def fraction(self,cues):
        x=cues[...,:64]
        total=x.square().sum(-1,keepdim=True)
        aligned=F.linear(x,self.axes).square().sum(-1,keepdim=True)
        return (aligned/total.clamp_min(1.e-6)).clamp(0.,1.)

    def contact(self,top,cues):
        signal=super().contact(top,cues)
        coupling=self.fraction(cues).square()
        return self.switches.bias+coupling*(signal-self.switches.bias)


class WideAperture(Aperture):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=Wide()


def load(item,device,arm="base"):
    net,d=assembly.load(item,"cpu")
    if arm=="wide":
        net=joint.extra(net,Wide)
    elif arm=="permuted":
        gen=torch.Generator().manual_seed(2111731)
        with torch.no_grad():
            net.axes.copy_(net.axes[:,torch.randperm(64,generator=gen)])
    elif arm!="base":
        raise ValueError(arm)
    return net.eval().to(device),d


@torch.no_grad()
def examples(net):
    positive=[]
    ignored=[]
    for j in range(16):
        idx=4110003+net.core.seed+10*j
        task=ui.make(idx,ui.practice(64,idx+437),"cpu","train")
        st=ui.start(net,task)
        # Snapshot the rendered practice pane after any delayed reveal.
        # No action is executed or credited during closed-form fitting.
        observation,e=ui.observe(task,st._replace(t=st.t+25))
        p,_=net.retina.sample(observation,st.live.retina)
        cue=p.optical[:,32:96]
        permit=~e.denied
        positive.append(cue[permit])
        ignored.append(cue[~permit])
    return torch.cat(positive),torch.cat(ignored)


def make(args):
    base,d=assembly.load(args.checkpoint,"cpu")
    assert type(base) is Rectified
    cfg=io.Config(**d["config"])
    ck.initialise(cfg.seed)
    net=Aperture(cfg.seed)
    changes=net.load_state_dict(base.state_dict(),strict=False)
    assert changes.missing_keys==["axes"] and not changes.unexpected_keys
    net.core.refresh()
    net.eval()
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    x,others=examples(net)
    eig,vec=torch.linalg.eigh(x.double().T @ x.double())
    assert eig[-3]>1.e-3
    with torch.no_grad():
        net.axes.copy_(vec[:,-3:].T.float())
    scores=net.fraction(x)
    assert float(scores.min())>.999
    params=net.unlock()
    opt=torch.optim.Adam(params,lr=cfg.lr,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:1.)
    opt.load_state_dict(d["optimizer"])
    sched.load_state_dict(d["scheduler"])
    cfg=dataclasses.replace(cfg,stage="rehearse_aperture",device="cpu")
    evidence=dict(fit="authorized light, top three uncentered eigenvectors",
         parent=ck.reference(ck.locate(args.checkpoint)),at=now(),seed=cfg.seed,
         positive=len(x),excluded=len(others),axes=net.axes.numel(),updates=0,
         parent_step=d["step"],min_power=float(scores.min()),spectrum=eig[-4:].tolist(),
         n_legacy=sum(a.numel() for a in net.core.cfb.parameters()),
         dims=net.dimensions(net.initial(1)),usd=0)
    path=ck.save(out,net,opt,sched,d["ctx"],d["scene"],cfg,d["step"],ck.source(),
                 {"calibration":evidence,"parent_rng":d["random"]})
    again,copy=assembly.load(ck.reference(path),"cpu")
    assert ck.differences(net.state_dict(),again.state_dict())==0
    assert ck.differences(d["ctx"],copy["ctx"])==0
    ck.record(out/"calibration.json",dict(**evidence,checkpoint=ck.reference(path),
           restored=True,sources=ck.source()))
    print(evidence,flush=True)


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="calibrate":
        p=argparse.ArgumentParser()
        p.add_argument("verb",choices=("calibrate",))
        p.add_argument("--checkpoint",required=True)
        p.add_argument("--name",required=True)
        make(p.parse_args())
    else:
        import sense_case
        sense_case.suite(sense_case.cli(("base","wide","permuted")),load)
