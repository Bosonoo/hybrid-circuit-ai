"""Calibrate the proximity contact and save an electrically erased twin."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from fit_steady import estimate,L2
from mature import RecentSpeed
from rejoin import Rejoin,Stitch
from steady import gain
from trainer import now
from visit_full import write,fp


def distances(seed,held):
    origin=(15931697 if held else 15911691)+seed
    r=np.random.default_rng(origin)
    y=r.permutation(4096)%2
    radius=r.uniform(0.,1.10,(len(y),2))
    idx=np.where(y==0)[0]
    radius[idx,r.integers(0,2,len(idx))]=r.uniform(1.50,96. if held else 6.,len(idx))
    angle=r.uniform(0.,2.*np.pi,radius.shape)
    vectors=np.stack((np.cos(angle),np.sin(angle)),2)*radius[:,:,None]
    return origin,torch.from_numpy(vectors).norm(dim=2),torch.from_numpy(y).double()


def audit(seed,coeff,held):
    origin,v,y=distances(seed,held)
    scores=gain(v[:,0].float(),v[:,1].float(),coeff)
    total=int(((scores>=.65)==y.bool()).sum())
    return dict(origin=origin,n=len(v),right=total,lowest_positive=float(scores[y==1].min()),
                highest_negative=float(scores[y==0].max()))


@torch.no_grad()
def assemble(a):
    origin=parent_check(a.checkpoint,"mature.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is RecentSpeed
    seed=parent.core.seed
    source=ck.source()
    for k in ("steady","mature","pending","two_paint","witness","local_order","fit_steady","duet","fine"):
        assert source[k+".py"]==d["sources"][k+".py"]
    stage="rehearse_erased" if a.erased else "rehearse_rejoin"
    cfg=replace(io.Config(**d["config"]),stage=stage)
    net=assembly.architecture(stage)(seed).eval()
    missing,extra=net.load_state_dict(parent.state_dict(),strict=False)
    assert missing==["near_coeff"] and not extra
    if a.erased:
        case=f"v2rejoin{seed}/u000600.pt"
        result=parent_check(case,"rejoin.json")
        assert result["source"]==origin["sha256"]
        twin,_=assembly.load(case,"cpu")
        assert type(twin) is Rejoin
        coeff=twin.near_coeff.clone()
    else:
        _,v,y=distances(seed,False)
        coeff=estimate(v,y)
    practice=audit(seed,coeff,False)
    held=audit(seed,coeff,True)
    assert practice["right"]==held["right"]==4096,(practice,held)
    net.near_coeff.copy_(coeff)
    net.core.refresh()
    if a.erased:
        assert ck.differences(net.state_dict(),twin.state_dict())==0.
    initial=net.initial(2)
    assert type(initial) is Stitch and ck.differences(initial[:-1],parent.initial(2))==0.
    assert initial.stitch.shape==(2,4) and not initial.stitch.any()
    neutral=io.Observation(torch.ones(2,3,128,128)*.5,torch.full((2,2),56.),torch.zeros(2,2),
         initial.held[:,:3],initial.held[:,3:],torch.full((2,),.02),torch.zeros(2),
         torch.ones(2,dtype=torch.bool))
    y,s,p=net.tick(neutral,initial)
    ref=parent.tick(neutral,parent.initial(2))
    assert type(s) is Stitch
    gap=ck.differences((y,s[:-1],p),ref)
    assert gap==0.
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=origin["sha256"],
              updates=0,solves=int(not a.erased),coeff=coeff.tolist(),l2=L2,iterations=24,
              device="cpu",os_input=False,usd=0)
    ck.record(out/"settings.json",dict(**info,at=now(),sources=source,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(out,"u000600",payload)
    restored,x=assembly.load(pt,"cpu")
    assert type(restored) is type(net) and ck.differences(payload,x)==0.
    assert ck.differences(restored.tick(neutral,restored.initial(2)),(y,s,p))==0.
    for k,v in d["model"].items():
        assert torch.equal(v,x["model"][k]),k
    ck.record(out/"rejoin.json",dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),
          practice=practice,held=held,neutral=gap,dimensions=restored.dimensions(restored.initial(1))))
    print(pt,cfg.stage,coeff.tolist(),practice,held,"initial gap",gap,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--erased",action="store_true")
    assemble(p.parse_args())
