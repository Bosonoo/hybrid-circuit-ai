"""Build one VISTA checkpoint only after both parent fingerprints match."""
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
from focal import Focal
from join_union import compare_inheritance,neutral
from ordered_scores import read
from site_scores import tally
from trainer import now
from union_model import Union
from visit_full import write,fp
from vista import Vista


@torch.no_grad()
def build(a):
    base=parent_check(a.checkpoint,"union.json")
    ref=parent_check(a.optics,"focal.json")
    study=ck.private(a.study)
    setting=read(study/"settings.json")
    evidence=read(study/"site_study.json")
    scores,_=tally(study)
    assert setting["checkpoint"]==a.optics and setting["seed"]==ref["seed"]==base["seed"]
    assert len(scores)==27 and evidence["passed"] and all(x["passed"] for x in scores)
    motion,d=assembly.load(a.checkpoint,"cpu")
    lens,z=assembly.load(a.optics,"cpu")
    assert type(motion) is Union and type(lens) is Focal
    seed=motion.core.seed
    add=("marker","remap","levels")
    count=compare_inheritance(d,z,("isolated",),add,("settle",))
    src=ck.source()
    for m in ("mature","two_paint","rejoin","contract","steady","duet","fine"):
        assert src[m+".py"]==d["sources"][m+".py"]==z["sources"][m+".py"]
    for m in ("union_model","unique_light","lead","fit_range"):
        assert src[m+".py"]==d["sources"][m+".py"]
    for m in ("focal","phase_field","pane_field","pane_sizes"):
        assert src[m+".py"]==z["sources"][m+".py"]==setting["sources"][m+".py"]
    for m in ("sites","site_probe"):
        assert src[m+".py"]==setting["sources"][m+".py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_vista")
    model=assembly.architecture(cfg.stage)(seed).eval()
    assert type(model) is Vista
    combined=dict(d["model"],**{k:z["model"][k] for k in add})
    model.load_state_dict(combined,strict=True)
    model.core.refresh()
    assert ck.differences(combined,model.state_dict())==0.
    initial=model.initial(2)
    assert ck.differences(initial,lens.initial(2))==0.
    obs=neutral(initial)
    result=model.tick(obs,initial)
    control=motion.tick(obs,motion.initial(2))
    y,new,p=result
    gap=ck.differences((y,type(control[1])(*new[:-1]),p),control)
    assert gap==0. and not new.lens.any()
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    meta=dict(seed=seed,checkpoint_parent=a.checkpoint,stage=cfg.stage,source=base["sha256"],
         optics=a.optics,eye=ref["sha256"],study=a.study,common=count,copied=add,
         updates=0,solves=0,device="cpu",os_input=False,usd=0)
    ck.record(out/"settings.json",dict(**meta,at=now(),sources=src,config=asdict(cfg)))
    payload=dict(d,model=model.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=meta)
    pt=write(out,"u000600",payload)
    restored,x=assembly.load(pt,"cpu")
    assert type(restored) is Vista and ck.differences(payload,x)==0.
    assert ck.differences(restored.tick(obs,restored.initial(2)),result)==0.
    sizes=restored.dimensions(restored.initial(1))
    ck.record(out/"vista.json",dict(**meta,neutral=gap,verified=True,checkpoint=pt,sha256=fp(pt),dimensions=sizes))
    print(pt,sizes["additions"],sum(sizes["state"].values()),len(scores),"optics panels",gap)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--optics",required=True)
    p.add_argument("--study",required=True)
    build(p.parse_args())
