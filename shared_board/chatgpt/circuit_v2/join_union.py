"""Verify parent identity before transferring one optical projection, offline."""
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
from lead import Lead
from unique_light import Unique
from union_model import Union
from trainer import now
from visit_full import write,fp


def compare_inheritance(a,b,left,right,changed):
    if a["config"]["seed"]!=b["config"]["seed"]:
        raise ValueError("Different released bases")
    x,y=a["model"],b["model"]
    if x.keys()-y.keys()!=set(left) or y.keys()-x.keys()!=set(right):
        raise ValueError("Unexpected projection")
    different={k for k in x.keys()&y.keys() if x[k].shape!=y[k].shape or
                 x[k].dtype!=y[k].dtype or not torch.equal(x[k],y[k])}
    if different!=set(changed):
        raise ValueError("Shared tensor mismatch: "+str(sorted(different)))
    return len(x.keys()&y.keys())-len(different)


def neutral(st):
    n=len(st.held)
    return io.Observation(torch.full((n,3,128,128),.5),torch.full((n,2),56.),torch.zeros(n,2),
           st.held[:,:3],st.held[:,3:],torch.full((n,),.02),torch.zeros(n),torch.ones(n,dtype=torch.bool))


@torch.no_grad()
def build(a):
    record=parent_check(a.checkpoint,"range.json")
    evidence=parent_check(a.optics,"unique.json")
    motor,d=assembly.load(a.checkpoint,"cpu")
    eye,x=assembly.load(a.optics,"cpu")
    assert type(motor) is Lead and d["config"]["stage"]=="rehearse_range"
    assert type(eye) is Unique and x["config"]["stage"]=="rehearse_unique"
    seed=motor.core.seed
    assert record["seed"]==seed==evidence["seed"]
    assert record["measures"]["range"]["passed"] and all(s["full"]["pass_light"] for s in evidence["tests"])
    count=compare_inheritance(d,x,("near_coeff",),("isolated",),("settle",))
    source=ck.source()
    for m in ("mature","two_paint","pending","contract","steady","duet","fine"):
        assert d["sources"][m+".py"]==source[m+".py"]==x["sources"][m+".py"]
    for m in ("lead","rejoin","fit_range"):
        assert d["sources"][m+".py"]==source[m+".py"]
    assert x["sources"]["unique_light.py"]==source["unique_light.py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_union")
    net=assembly.architecture(cfg.stage)(seed).eval()
    assert type(net) is Union
    combined=dict(d["model"],isolated=x["model"]["isolated"])
    net.load_state_dict(combined,strict=True)
    net.core.refresh()
    assert ck.differences(combined,net.state_dict())==0.
    assert net.settle.tolist()==record["coeff"] and net.isolated.flatten().tolist()==evidence["coeff"]
    initial=net.initial(2)
    assert ck.differences(initial,motor.initial(2))==0.
    obs=neutral(initial)
    result=net.tick(obs,initial)
    gap=ck.differences(result,motor.tick(obs,motor.initial(2)))
    assert not gap
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    info=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=record["sha256"],
             optics=a.optics,eye=evidence["sha256"],common=count,copied=["isolated"],
             updates=0,solves=0,coeff=net.isolated.flatten().tolist(),brake=net.settle.tolist(),
             device="cpu",os_input=False,usd=0)
    ck.record(out/"settings.json",dict(**info,at=now(),sources=source,config=asdict(cfg)))
    payload=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(out,"u000600",payload)
    restored,y=assembly.load(pt,"cpu")
    assert type(restored) is Union and ck.differences(payload,y)==0.
    assert ck.differences(restored.tick(obs,restored.initial(2)),result)==0.
    dimensions=restored.dimensions(restored.initial(1))
    ck.record(out/"union.json",dict(**info,neutral=gap,verified=True,checkpoint=pt,
              sha256=fp(pt),dimensions=dimensions))
    print(pt,count,"shared",dimensions["additions"],"additions",sum(dimensions["state"].values()),"live")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--optics",required=True)
    p.add_argument("--name",required=True)
    build(p.parse_args())
