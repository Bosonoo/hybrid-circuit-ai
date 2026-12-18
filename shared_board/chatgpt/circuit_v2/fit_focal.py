"""Fit a screen-axis calibration for each of two magnifications."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from focal import Focal
from focal_lab import PRACTICE,COUNT,L2,fit
from phase_field import Neighbour
from trainer import now
from visit_full import write,fp


@torch.no_grad()
def build(a):
    record=parent_check(a.checkpoint,"neighbour.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Neighbour and record["seed"]==parent.core.seed
    seed=parent.core.seed
    source=ck.source()
    for file in ("pane_field","pane_sizes","phase_field","rejoin","mature","two_paint","page","focus"):
        assert source[file+".py"]==d["sources"][file+".py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_focal")
    net=assembly.architecture(cfg.stage)(seed).eval()
    assert type(net) is Focal
    missing,excess=net.load_state_dict(parent.state_dict(),strict=False)
    assert set(missing)=={"remap","levels"} and not excess
    net.core.refresh()
    coefficients,reference,rms=fit(seed,net.marker)
    assert coefficients.isfinite().all() and reference.isfinite().all()
    net.remap.copy_(coefficients)
    net.levels.copy_(reference)
    initial=net.initial(2)
    assert ck.differences(initial,parent.initial(2))==0.
    raw=io.Observation(torch.ones(2,3,128,128)*.5,torch.full((2,2),56.),torch.zeros(2,2),
         initial.held[:,:3],initial.held[:,3:],torch.full((2,),.02),torch.zeros(2),
         torch.ones(2,dtype=torch.bool))
    local=net.tick(raw,initial)
    assert ck.differences(local,parent.tick(raw,initial))==0.
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=record["sha256"],
         updates=0,solves=256,n=COUNT,origin=PRACTICE+seed,ridge=L2,light_error=rms,
         references=reference.tolist(),device="cpu",os_input=False,usd=0)
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(**info,at=now(),sources=source,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(out,"u000600",payload)
    after,x=assembly.load(pt,"cpu")
    assert type(after) is Focal and ck.differences(payload,x)==0.
    assert ck.differences(after.tick(raw,after.initial(2)),local)==0.
    for k,v in d["model"].items():
        assert torch.equal(x["model"][k],v)
    ck.record(out/"focal.json",dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),neutral=0.,
                                  dimensions=after.dimensions(after.initial(1))))
    print(pt,rms,reference.tolist(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    build(p.parse_args())
