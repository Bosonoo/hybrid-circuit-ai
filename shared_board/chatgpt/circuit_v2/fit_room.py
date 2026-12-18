"""Fit an optical alignment to synthetic registration lights only."""
from dataclasses import asdict,replace
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from fit_steady import estimate,L2
from join_union import neutral
from trainer import now
from visit_full import write,fp
from vista import Vista,Room,tint,opponent


PRACTICE=16811951
HELD=16831957


def sample(seed,blind=False):
    source=(HELD if blind else PRACTICE)+seed
    rng=torch.Generator().manual_seed(source)
    n=4096 if blind else 2048
    rand=lambda *shape:torch.rand((n,*shape),generator=rng)
    kind=torch.randperm(n,generator=rng)%2
    sign=torch.where(rand()<.5,-1.,1.)
    axis=torch.arange(16)//4
    glyph=((axis[:,None]+axis[None])%2).float()-.5
    mean=.46+.08*rand()
    amplitude=(.19+.54*rand() if blind else .24+.42*rand())*sign
    shift=torch.where(kind.bool(),(.074+.074*rand() if blind else .085+.058*rand()),
                      .007*rand())*torch.where(rand()<.5,-1.,1.)
    base=mean[:,None,None]+amplitude[:,None,None]*glyph
    marks=torch.stack((base+shift[:,None,None],base,base-shift[:,None,None]),1)
    noise=(.038 if blind else .026)*(rand(3,16,16)-.5)
    return (marks+noise).clamp(0.,1.),kind


def calibrate(seed):
    strips,y=sample(seed)
    x=opponent(strips)
    coeff=estimate(torch.stack((x,x),1).double(),y.double())
    data=[]
    for blind in (False,True):
        plate,label=sample(seed,blind)
        p=tint(plate,coeff)
        wanted=label.bool()
        after=p>.5
        correct=after==wanted
        data.append(dict(held=blind,n=len(p),header=int((correct&wanted).sum()),
                plain=int((correct&~wanted).sum()),minimum=float(p[wanted].min()),
                maximum=float(p[~wanted].max()),passed=bool(correct[wanted].float().mean()>=.99 and
                correct[~wanted].float().mean()>=.99 and not (after&~wanted).any())))
    return coeff,data


@torch.no_grad()
def build(a):
    meta=parent_check(a.checkpoint,"vista.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    seed=parent.core.seed
    assert type(parent) is Vista and parent.core.seed==meta["seed"]
    source=ck.source()
    for key in ("vista","focal","sites","union_model","unique_light","lead","pane_field","fit_steady"):
        assert d["sources"][key+".py"]==source[key+".py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_room")
    net=assembly.architecture(cfg.stage)(seed).eval()
    assert type(net) is Room
    missing,extra=net.load_state_dict(d["model"],strict=False)
    assert missing==["tint"] and not extra
    net.core.refresh()
    coeff,banks=calibrate(seed)
    net.tint.copy_(coeff)
    assert coeff.isfinite().all()
    first=net.initial(2)
    obs=neutral(first)
    assert ck.differences(first,parent.initial(2))==0.
    result=net.tick(obs,first)
    gap=ck.differences(result,parent.tick(obs,parent.initial(2)))
    assert gap==0.
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=meta["sha256"],
             device="cpu",updates=0,solves=1,steps=24,l2=L2,training=PRACTICE+seed,held=HELD+seed,
             usd=0,os_input=False)
    ck.record(out/"settings.json",dict(**info,at=now(),sources=source,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(out,"u000600",payload)
    after,x=assembly.load(pt,"cpu")
    assert type(after) is Room and ck.differences(payload,x)==0.
    assert ck.differences(after.tick(obs,after.initial(2)),result)==0.
    assert all(torch.equal(v,x["model"][k]) for k,v in d["model"].items())
    ck.record(out/"room.json",dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),neutral=gap,
                coeff=coeff.tolist(),checks=banks,dimensions=net.dimensions(net.initial(1))))
    print(pt,coeff.tolist(),banks,flush=True)
    if not all(g["passed"] for g in banks):
        raise RuntimeError("The aperture did not qualify")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    build(p.parse_args())
