"""A two-coefficient detector fitted on random flat and sparse patches."""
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
from quiet_ink import QuietInk,strength,contact
from trainer import now
from visit_full import write,fp
from vista import Room


TRAIN=16911991
HELD=16931993


def lessons(seed,held=False):
    n=4096 if held else 2048
    rng=torch.Generator().manual_seed((HELD if held else TRAIN)+seed)
    def random(*dims):
        return torch.rand(n,*dims,generator=rng)
    y=(torch.randperm(n,generator=rng)%2).bool()
    amplitude=(.56+.43*random()) if not held else (.53+.45*random())
    # Ink occupies two to ten randomly located samples after the first
    # quiet scanline. Flat and active samples have the same channel noise.
    size=2+torch.arange(n)%9
    ix=random(120).argsort(1)<size[:,None]
    spot=torch.nn.functional.pad(ix,(8,0))
    residual=(random(128)-.5)*(.002+.035*random(1))
    image=residual+spot*(y*amplitude)[:,None]
    polarity=torch.where(random()<.5,-1.,1.)
    absolute=torch.where(torch.arange(n)%3==0,.065,.19+random()*.57)
    pixels=torch.where(polarity>0.,.11,.89)[:,None]+image*(polarity*absolute)[:,None]
    energy=strength(pixels,torch.ones_like(pixels),absolute)
    return energy,y,absolute


def fit(seed):
    x,y,_=lessons(seed)
    coef=estimate(torch.stack((x,x),1).double(),y.double())
    result=[]
    for bank in (False,True):
        x,y,contrast=lessons(seed,bank)
        p=contact(x,coef)
        correct=(p>=.5)==y
        for faint in (False,True):
            group=(contrast<.1)==faint
            active=group&y
            blank=group&~y
            result.append(dict(held=bank,faint=faint,n=int(group.sum()),n_ink=int(active.sum()),
                 n_plain=int(blank.sum()),ink=int(correct[active].sum()),plain=int(correct[blank].sum()),
                 maximum_blank=float(x[blank].max()),minimum_ink=float(x[active].min()),
                 passed=bool(correct[active].float().mean()>=.99 and correct[blank].float().mean()>=.99)))
    return coef,result


@torch.no_grad()
def build(a):
    source=parent_check(a.checkpoint,"room.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Room and source["seed"]==parent.core.seed
    seed=parent.core.seed
    src=ck.source()
    for k in ("vista","shade","optical_links","phase_field","pane_field","sites","focal","page","keystroke"):
        assert src[k+".py"]==d["sources"][k+".py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_quietink")
    net=assembly.architecture(cfg.stage)(seed).eval()
    assert type(net) is QuietInk
    missing,extra=net.load_state_dict(d["model"],strict=False)
    assert missing==["sensitivity"] and not extra
    net.core.refresh()
    coef,checks=fit(seed)
    assert coef.isfinite().all() and coef[1]>0
    net.sensitivity.copy_(coef)
    st=net.initial(2)
    assert ck.differences(st,parent.initial(2))==0.
    obs=neutral(st)
    result=net.tick(obs,st)
    gap=ck.differences(result,parent.tick(obs,parent.initial(2)))
    assert gap==0.
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=source["sha256"],
              device="cpu",updates=0,solves=1,ridge=L2,steps=24,study=TRAIN+seed,
              held=HELD+seed,usd=0,os_input=False)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000600",payload)
    another,x=assembly.load(pt,"cpu")
    assert type(another) is QuietInk and ck.differences(payload,x)==0.
    assert ck.differences(another.tick(obs,another.initial(2)),result)==0.
    assert all(torch.equal(t,x["model"][k]) for k,t in d["model"].items())
    threshold=float(-coef[0]/coef[1])
    ck.record(folder/"quietink.json",dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),
         neutral=gap,checks=checks,coeff=coef.tolist(),threshold=threshold,dimensions=net.dimensions(net.initial(1))))
    print(pt,threshold,checks[2:],flush=True)
    if not all(z["passed"] for z in checks):
        raise RuntimeError("Sensitivity calibration failed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    build(p.parse_args())
