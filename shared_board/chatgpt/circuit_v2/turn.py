"""Learn a polarity contact for orienting during a visible stroke."""
import argparse
from dataclasses import replace,asdict
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F

import assembly
import balance
import checkpoint as ck
from colour import preference
import contract as io
import paper_window as w
from trainer import now
from weave import Weave,replay
from word_contact import identify,unpack


class Turn(Weave):
    def __init__(self,seed):
        super().__init__(seed)
        self.pole=torch.nn.Parameter(torch.zeros(4))

    def redirect(self,obs,st):
        x,_,_,ready,_=unpack(st.retina)
        current=(16.*self.retina.evidence(x)).softmax(1)
        excitation=(current @ self.pole).clamp(0.,1.)
        # Existing pressure, prior feedback and depressed contact. The latter
        # holds the new sensitivity briefly across the physical release.
        last,_,wear=st.retina.activity[:,70:73].unbind(1)
        load=torch.maximum(obs.buttons[:,0],torch.maximum(last,2.*wear)).clamp(0.,1.)
        stripe=identify(obs.pixels[:,1,:8,:8].flatten(1)).flatten()
        available=ready.flatten()*preference(st).abs()
        return excitation*load*stripe*available

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if not cut:
            gain=self.redirect(obs,st)
            r,g,b=obs.pixels.unbind(1)
            mix=gain[:,None,None]*(b-r)
            obs=obs._replace(pixels=torch.stack((r+mix,g,b-mix),1))
        return super().tick(obs,st,text,valid,cut)


def fit(a):
    started=time.perf_counter()
    base,d=assembly.load(a.checkpoint,"cpu")
    assert type(base) is Weave
    seed=base.core.seed
    parent=ck.locate(a.checkpoint).parent
    summary=json.loads((parent/"summary.json").read_text())
    src=ck.source()
    for k in ("weave.py","fit_weave.py","balance.py","word_contact.py","colour.py","residual.py"):
        assert d["sources"][k]==src[k],k
    assert summary["verified"] and summary["exact"]==1024 and summary["after"]["gap"]<1.e-5
    net=Turn(seed)
    err=net.load_state_dict(base.state_dict(),strict=False)
    assert err.missing_keys==["pole"] and not err.unexpected_keys
    net.core.refresh()
    net.eval().requires_grad_(False)
    net.pole.requires_grad_(True)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_turn",lr=.05)
    group=[balance.practice(seed,j) for j in range(8)]
    text=sum((m for m,_ in group),[])
    roles=torch.tensor([int(z) for _,y in group for z in y])
    target=(roles==3).float()
    assert int(target.sum())==256
    x=replay(net,w.Pad("cpu"),text)
    assert torch.equal(x[-128:],unpack(d["ctx"]["live"].retina)[0])
    current=(16.*net.retina.evidence(x)).softmax(1).detach()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=seed,checkpoint=a.checkpoint,stage=cfg.stage,
        config=asdict(cfg),first=1,last=250,os_input=False,at=now(),device="cpu",sources=src,
        supplied="change preferred colour on a held drag",observations_reused=True,
        dimensions=net.dimensions(net.initial(1)),usd=0))
    opt=torch.optim.Adam([net.pole],lr=cfg.lr,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    def count():
        return int((((current @ net.pole.detach())>0.)==target.bool()).sum())
    initial=count()
    for j in range(1,251):
        opt.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(current @ net.pole,target)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_([net.pole],1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if j in (1,10,25,50,100,150,200,250):
            ck.log(folder/"steps.jsonl",dict(step=j,grad=float(grad),loss=float(loss.detach()),correct=count()))
    for k,v in base.state_dict().items():
        assert torch.equal(v,net.state_dict()[k]),k
    stats=dict(initial=initial,final=count(),n=1024,distinct=len(set(text)),exact=1024,
               fitted=4,reused=True,values=net.pole.detach().tolist())
    pt=ck.reference(ck.save(folder,net,opt,sched,d["ctx"],d["scene"],cfg,250,src,
                    dict(parent=a.checkpoint,practice=stats)))
    restored,doc=assembly.load(pt,"cpu")
    assert ck.differences(restored.state_dict(),net.state_dict())==0.
    assert ck.differences(doc["ctx"],d["ctx"])==0.
    ck.record(folder/"summary.json",dict(seed=seed,through=250,step=250,checkpoint=pt,
        verified=True,per_stream=448,seconds=0.,elapsed=time.perf_counter()-started,usd=0,**stats))
    print(pt,stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--checkpoint",required=True)
    fit(parser.parse_args())
