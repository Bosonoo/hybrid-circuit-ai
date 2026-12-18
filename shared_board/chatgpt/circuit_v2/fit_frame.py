"""Learn one signed optical receptor on labelled practice glimpses."""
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
from pane_field import Frame,Focus,unit
from paper_window import Pad
from rejoin import Rejoin
from trainer import now
from visit_full import write,fp


PRACTICE=16311793


def calibrate(seed):
    origin=PRACTICE+seed
    g=torch.Generator().manual_seed(origin)
    n=512
    sign=(torch.randperm(n,generator=g)%2).float()*2.-1.
    glyph=Pad("cpu").light
    mean=.5+.12*(torch.rand(n,generator=g)-.5)
    contrast=.08+.63*torch.rand(n,generator=g)
    ink=mean[:,None,None]+(sign*contrast)[:,None,None]*(glyph-.5)
    samples=ink+.012*torch.randn(n,16,16,generator=g)
    patch=(samples-samples.mean((-2,-1),keepdim=True))*sign[:,None,None]
    # A tied correlation fit on both optical polarities.
    voltage=unit(patch.mean(0,keepdim=True)[:,None])
    response=(unit(samples)*voltage[0]).sum((-2,-1))
    right=int(((response*sign)>.0).sum())
    return voltage,dict(n=n,origin=origin,right=right,minimum=float(response.abs().min()))


@torch.no_grad()
def assemble(a):
    origin=parent_check(a.checkpoint,"rejoin.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Rejoin
    seed=parent.core.seed
    source=ck.source()
    for k in ("rejoin","mature","steady","pending","two_paint","contract","duet","fine"):
        assert source[k+".py"]==d["sources"][k+".py"]
    stage="rehearse_frame"
    cfg=replace(io.Config(**d["config"]),stage=stage)
    net=assembly.architecture(stage)(seed).eval()
    coeff,practice=calibrate(seed)
    assert practice["right"]==512 and type(net) is Frame
    missing,extra=net.load_state_dict(parent.state_dict(),strict=False)
    assert missing==["marker"] and not extra
    net.marker.copy_(coeff)
    net.core.refresh()
    initial=net.initial(2)
    assert type(initial) is Focus and ck.differences(initial[:-1],parent.initial(2))==0.
    assert initial.lens.shape==(2,7) and not initial.lens.any()
    neutral=io.Observation(torch.ones(2,3,128,128)*.5,torch.full((2,2),56.),torch.zeros(2,2),
         initial.held[:,:3],initial.held[:,3:],torch.full((2,),.02),torch.zeros(2),
         torch.ones(2,dtype=torch.bool))
    y,s,p=net.tick(neutral,initial)
    ref=parent.tick(neutral,parent.initial(2))
    assert type(s) is Focus
    gap=ck.differences((y,s[:-1],p),ref)
    assert gap==0.
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=origin["sha256"],
              updates=0,solves=1,practice=practice,
              device="cpu",os_input=False,usd=0)
    ck.record(out/"settings.json",dict(**info,at=now(),sources=source,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(out,"u000600",payload)
    restored,x=assembly.load(pt,"cpu")
    assert type(restored) is type(net) and ck.differences(payload,x)==0.
    assert ck.differences(restored.tick(neutral,restored.initial(2)),(y,s,p))==0.
    for k,v in d["model"].items():
        assert torch.equal(v,x["model"][k]),k
    ck.record(out/"lens_fit.json",dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),
          neutral=gap,dimensions=restored.dimensions(restored.initial(1))))
    print(pt,cfg.stage,practice,"initial gap",gap,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    assemble(p.parse_args())
