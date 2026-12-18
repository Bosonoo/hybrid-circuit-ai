"""Same coefficients, new source of inhibition."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from rejoin import Rejoin,Stitch
from trainer import now
from visit_full import write,fp


@torch.no_grad()
def assemble(a):
    origin=parent_check(a.checkpoint,"rejoin.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Rejoin
    seed=parent.core.seed
    source=ck.source()
    for k in ("rejoin","mature","steady","pending","two_paint","contract","duet","fine"):
        assert source[k+".py"]==d["sources"][k+".py"]
    stage="rehearse_lead"
    cfg=replace(io.Config(**d["config"]),stage=stage)
    net=assembly.architecture(stage)(seed).eval()
    net.load_state_dict(parent.state_dict(),strict=True)
    net.core.refresh()
    initial=net.initial(2)
    assert type(initial) is Stitch and ck.differences(initial,parent.initial(2))==0.
    assert initial.stitch.shape==(2,4) and not initial.stitch.any()
    neutral=io.Observation(torch.ones(2,3,128,128)*.5,torch.full((2,2),56.),torch.zeros(2,2),
         initial.held[:,:3],initial.held[:,3:],torch.full((2,),.02),torch.zeros(2),
         torch.ones(2,dtype=torch.bool))
    y,s,p=net.tick(neutral,initial)
    ref=parent.tick(neutral,parent.initial(2))
    assert type(s) is Stitch
    gap=ck.differences((y,s,p),ref)
    assert gap==0.
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=origin["sha256"],
              updates=0,solves=0,coeff=net.settle.tolist(),
              device="cpu",os_input=False,usd=0)
    ck.record(out/"settings.json",dict(**info,at=now(),sources=source,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(out,"u000600",payload)
    restored,x=assembly.load(pt,"cpu")
    assert type(restored) is type(net) and ck.differences(payload,x)==0.
    assert ck.differences(restored.tick(neutral,restored.initial(2)),(y,s,p))==0.
    for k,v in d["model"].items():
        assert torch.equal(v,x["model"][k]),k
    ck.record(out/"lead.json",dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),
          neutral=gap,dimensions=restored.dimensions(restored.initial(1))))
    print(pt,cfg.stage,net.settle.tolist(),"initial gap",gap,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    assemble(p.parse_args())
