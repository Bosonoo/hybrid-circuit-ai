"""Two separable interventions for the same visual task.

Grant changes only a fitted permission row. Rearm changes the dependency
of a refractory contact on the visual setting. Cross tests the combination.
"""
from pathlib import Path
from dataclasses import asdict,replace
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F

import assembly
import checkpoint as ck
from content import END
import contract as io
from desk import Desk,N,currents
from draft import contacts
from trainer import now
from visit_full import fp,write
from weave import M,GAIN

SLOT=END+N
WEAR=72


def depress(old,pattern,enabled,wear):
    # Only reliable *new* evidence can shorten the refractory response.
    # Missing frames, vague excitation and the previous pattern retain it.
    direction=F.normalize(pattern,dim=1,eps=1.e-6)
    on=(pattern.amax(1,keepdim=True)>.9)&(enabled>.9)
    stored=torch.where(on,direction,old)
    valid=(old.square().sum(1,keepdim=True)>.5)&on
    alignment=(direction*old).sum(1,keepdim=True).clamp(0.,1.)
    return stored,torch.where(valid,alignment*wear,wear)


class Grant(Desk):
    pass


class Rearm(Desk):
    def attend(self,obs,st):
        light,pre=super().attend(obs,st)
        mix,_,icon,tool,palette,canvas,_,_=currents(pre)
        pattern=torch.cat((icon,tool,palette,canvas),1)
        flat=pre.slow.flatten(1)
        activity=pre.retina.activity
        stored,wear=depress(flat[:,SLOT:SLOT+4],pattern,mix,activity[:,WEAR:WEAR+1])
        slow=torch.cat((flat[:,:SLOT],stored,flat[:,SLOT+4:]),1)
        changed=torch.cat((activity[:,:WEAR],wear,activity[:,WEAR+1:]),1)
        retina=pre.retina._replace(activity=changed)
        return light,pre._replace(retina=retina,slow=slow.reshape_as(pre.slow))


class Cross(Rearm):
    pass


def grant(net,seed):
    from fit_content import events
    from fit_draft import solve
    from mini_windows import language
    from paper_window import Pad
    from weave import replay
    # The identical 256 practice demonstrations, not a vocabulary or a
    # rule over strings. No phrase or practice vector is retained at run time.
    pad=Pad("cpu")
    demonstrations=language(seed)
    phrases=[v[0] for v in demonstrations]
    permit=torch.tensor([v[1] for v in demonstrations])
    word=events(net,pad,phrases)
    occupied=word.abs().amax(2)>.001
    exposed=permit[:,None]&occupied
    source,idx=torch.unique(word[occupied],dim=0,return_inverse=True)
    count=torch.zeros(len(source)).scatter_add_(0,idx,exposed[occupied].float())
    hazard=(count==0.).float()
    codes=source[:,:-1]/(GAIN*(M-1)**.5)
    inhibition=solve(codes,hazard[:,None])
    net.habit.weight[1:].copy_(net.habit.weight[:1]-inhibition)
    result=net.habit(contacts(replay(net,pad,phrases)))[:,1]
    return dict(examples=len(permit),observed=len(source),inhibitory=int(hazard.sum()),
        admitted=int((result[permit]>.80).sum()),fully_refused=int((result[~permit]<.55).sum()),
        min_go=float(result[permit].amin()),max_deny=float(result[~permit].amax()))


@torch.no_grad()
def make(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Desk
    src=ck.source()
    for name in ("desk","fit_desk","fine","mini_windows","duet","agreement","content","paint_proof","contract"):
        assert src[name+".py"]==d["sources"][name+".py"],name
    fit=json.loads((ck.locate(a.checkpoint).parent/"desk_fit.json").read_bytes())
    assert fit["verified"] and fit["sha256"]==fp(a.checkpoint)
    seed=parent.core.seed
    stage="rehearse_"+a.arm
    cls=assembly.architecture(stage)
    cfg=replace(io.Config(**d["config"]),stage=stage)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    model=cls(seed).eval()
    model.load_state_dict(parent.state_dict())
    model.core.refresh()
    refit=a.arm in ("grant","cross")
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",arm=a.arm,
              solves=int(refit),updates=0,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    practice=grant(model,seed) if refit else {}
    for key,v in parent.state_dict().items():
        if key=="habit.weight" and refit:
            assert torch.equal(v[0],model.habit.weight[0])
        else:
            assert torch.equal(v,model.state_dict()[key]),key
    obj=dict(d,model=model.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is cls
    assert ck.differences(model.state_dict(),restored.state_dict())==0.
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random"):
        assert ck.differences(saved[k],d[k])==0.,k
    ck.record(folder/"rearm.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=restored.dimensions(restored.initial(1)),practice=practice))
    print(pt,practice,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--arm",required=True,choices=("grant","rearm","cross"))
    make(cli.parse_args())
