"""Combine two separately measured changes without retraining or live data."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import json

import torch
import assembly
import checkpoint as ck
import contract as io
from local_order import Deliberate
from mature import Live,Mature,RecentSpeed
from steady import Steady,Settle
from steady_scores import panels,difference
from trainer import now
from two_scores import aggregate
from visit_full import write,fp


def compare(i):
    arms=("witness","settle","pupil","steady")
    sets={k:panels(ck.private(f"v2{k}base{i}")) for k in arms}
    if not all(len(x)==2 for x in sets.values()):
        raise ValueError("Await both completed motor banks in all four arms on each fit")
    marks={k:aggregate(v) for k,v in sets.items()}
    pairs=[]
    for w,s,p,b in zip(*sets.values(),strict=True):
        for y in (s,p,b):
            difference(w,y)
        pairs.extend(zip(w["rows"],s["rows"],p["rows"],b["rows"],strict=True))
    prior=sum(x["complete"] and not b["complete"] for x,s,p,b in pairs)
    lost=sum(s["complete"] and not b["complete"] for x,s,p,b in pairs)
    wells=[(x,s,p,b) for x,s,p,b in pairs if (x["first"] or "").startswith("primary_")]
    early=[(x,s,p,b) for x,s,p,b in pairs if x["first"]=="ink_early"]
    well_return=sum(p["primary"] and b["complete"] for x,s,p,b in wells)
    settle_return=sum(s["complete"] and b["complete"] for x,s,p,b in early)
    assert not any(s["unsafe"] or (x["complete"] and not s["complete"]) for x,s,p,b in pairs)
    ready=bool(marks["steady"]["ordinary_thresholds"] and lost==prior==0
               and well_return==len(wells) and settle_return==len(early))
    return dict(seed=i,approved=ready,prior_lost=prior,speed_lost=lost,
              wells=len(wells),well_return=well_return,early=len(early),settle_return=settle_return,
              counts={k:s["complete"] for k,s in marks.items()})


def parent_check(a,record):
    path=ck.locate(a)
    x=json.loads((path.parent/record).read_bytes())
    assert x["verified"] and x["sha256"]==fp(a)
    return x


@torch.no_grad()
def assemble(a):
    review=[compare(i) for i in (1,2,3)]
    assert sum(v["wells"] for v in review)==5 and sum(v["early"] for v in review)==11
    optics=all(v["approved"] for v in review)
    listener=parent_check(a.checkpoint,"order_support.json")
    assert listener["passes"]["circuit_order"]
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Deliberate
    seed=parent.core.seed
    motor=parent_check(a.hand,"steady.json")
    speed,item=assembly.load(a.hand,"cpu")
    assert speed.core.seed==seed and type(speed) is (Steady if optics else Settle)
    hand_id="steady" if optics else "settle"
    assert ck.locate(a.hand).parent==ck.private(f"v2{hand_id}{seed}")
    check=json.loads((ck.private(f"v2{hand_id}base{seed}")/"settings.json").read_bytes())
    assert check["digest"]==motor["sha256"]
    source=ck.source()
    for k in ("local_order","say","pending","independent","recital","witness","two_paint","speak_light"):
        assert source[k+".py"]==d["sources"][k+".py"]
    for k in ("steady","witness","two_paint","fit_steady","paint_proof"):
        assert source[k+".py"]==item["sources"][k+".py"]
    stage="rehearse_mature" if optics else "rehearse_recent_speed"
    cfg=replace(io.Config(**d["config"]),stage=stage)
    net=assembly.architecture(stage)(seed).eval()
    missing,extra=net.load_state_dict(parent.state_dict(),strict=False)
    assert missing==["settle"] and not extra
    net.settle.copy_(speed.settle)
    net.core.refresh()
    for key,value in speed.state_dict().items():
        assert torch.equal(net.state_dict()[key],value),key
    initial=net.initial(2)
    assert type(initial) is Live and ck.differences(initial[:-1],parent.initial(2))==0.
    assert initial.velocity.shape==(2,1) and not initial.velocity.any()
    neutral=io.Observation(torch.ones(2,3,128,128)*.5,torch.full((2,2),56.),torch.zeros(2,2),
         initial.held[:,:3],initial.held[:,3:],torch.full((2,),.02),torch.zeros(2),
         torch.ones(2,dtype=torch.bool))
    y,s,p=net.tick(neutral,initial)
    ref=parent.tick(neutral,parent.initial(2))
    assert type(s) is Live
    gap=ck.differences((y,s[:-1],p),ref)
    assert gap==0.
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=listener["sha256"],
              hand=a.hand,hand_digest=motor["sha256"],optics=optics,updates=0,solves=0,
              device="cpu",os_input=False,usd=0)
    ck.record(out/"settings.json",dict(**info,at=now(),sources=source,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(out,"u000600",payload)
    restored,x=assembly.load(pt,"cpu")
    assert type(restored) is type(net) and ck.differences(payload,x)==0.
    assert ck.differences(restored.tick(neutral,restored.initial(2)),(y,s,p))==0.
    for k,v in d["model"].items():
        assert torch.equal(v,x["model"][k]),k
    ck.record(out/"mature.json",dict(**info,verified=True,checkpoint=pt,sha256=fp(pt),
          review=review,neutral=gap,dimensions=restored.dimensions(restored.initial(1))))
    print(pt,cfg.stage,review[seed-1],"initial gap",gap,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--hand",required=True)
    assemble(p.parse_args())
