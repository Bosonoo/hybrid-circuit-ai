"""Independent calibration and assembly. No saved trial enters the fit."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
import contract as io
from steady import Stability,gain
from trainer import now
from visit_full import fp,write
from witness import Witness


PRACTICE=15511559
HELD=15531587
L2=.0001


def series(seed,held):
    r=np.random.default_rng((HELD if held else PRACTICE)+seed)
    y=r.permutation(2048)%2
    v=r.uniform(0.,.24,(len(y),2))
    idx=np.where(y==0)[0]
    v[idx,r.integers(0,2,len(idx))]=r.uniform(.36,6. if held else 1.8,len(idx))
    return torch.from_numpy(v),torch.from_numpy(y).double()


def estimate(v,y):
    x=torch.stack((torch.ones_like(y),v.amax(1)),1)
    coeff=torch.zeros(2,dtype=torch.double)
    for _ in range(24):
        value=(x @ coeff).sigmoid()
        gradient=x.T @ (value-y)+L2*coeff
        curvature=x.T @ ((value*(1.-value))[:,None]*x)+L2*torch.eye(2,dtype=x.dtype)
        coeff=coeff-torch.linalg.solve(curvature,gradient)
    return coeff.float()


def audit(seed,params,held):
    v,y=series(seed,held)
    response=gain(v[:,0].float(),v[:,1].float(),params)
    target=y>.5
    emitted=response>=.65
    return dict(n=len(y),complete=int((target==emitted).sum()),early=int((~target&emitted).sum()),
            withheld=int((target&~emitted).sum()),lowest=float(response[target].min()),
            peak=float(response[~target].max()))


@torch.no_grad()
def fit(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Witness
    seed=parent.core.seed
    previous=json.loads((ck.locate(a.checkpoint).parent/"witness.json").read_bytes())
    assert previous["verified"] and fp(a.checkpoint)==previous["sha256"]
    src=ck.source()
    for m in ("witness","two_paint","two_school","word_clock","paint_proof","ground"):
        assert d["sources"][m+".py"]==src[m+".py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_"+a.arm)
    model=assembly.architecture(cfg.stage)(seed).eval()
    fitted=isinstance(model,Stability)
    missing,extra=model.load_state_dict(parent.state_dict(),strict=False)
    assert not extra and missing==(["settle"] if fitted else [])
    model.core.refresh()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(parent=a.checkpoint,digest=fp(a.checkpoint),seed=seed,stage=cfg.stage,
        device="cpu",arm=a.arm,updates=0,solves=int(fitted),os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,
              practice=PRACTICE+seed,test=HELD+seed,l2=L2,iterations=24))
    scores={}
    if fitted:
        coeff=estimate(*series(seed,False))
        model.settle.copy_(coeff)
        scores=dict(coeff=coeff.tolist(),practice=audit(seed,coeff,False),held=audit(seed,coeff,True))
    record=dict(d,model=model.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=meta)
    pt=write(folder,"u000250",record)
    after,x=assembly.load(pt,"cpu")
    assert ck.differences(x["model"],model.state_dict())==0.
    assert ck.differences(after.initial(1),model.initial(1))==0.
    for k,t in d["model"].items():
        assert torch.equal(x["model"][k],t)
    ck.record(folder/"steady.json",dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=after.dimensions(after.initial(1)),**scores))
    print(pt,scores,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--arm",choices=("settle","pupil","steady"),required=True)
    fit(p.parse_args())
