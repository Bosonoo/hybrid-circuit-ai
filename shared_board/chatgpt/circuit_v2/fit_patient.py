"""Preserve earlier weights while adding four prior-drive currents."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from mature import RecentSpeed
from steady import Steady
from steady_scores import difference,panels
from sustain import Brush,Patient
from trainer import now
from two_scores import aggregate
from visit_full import fp,write


def grade():
    review=[]
    for i in (1,2,3):
        banks=panels(ck.private(f"v2patientbase{i}"))
        assert len(banks)==2
        summary=aggregate(banks)
        for other in ("settle","steady","witness","pupil"):
            ref=panels(ck.private(f"v2{other}base{i}"))
            for x,y in zip(ref,banks,strict=True):
                delta,_=difference(x,y)
                assert not (delta["lost"] or delta["lost_negative"] or delta["new_unsafe"])
        assert summary["ordinary_thresholds"]
        assert summary["complete"]==summary["legal"]==128
        assert summary["typed"]==summary["read"]==256
        assert summary["denied"]==summary["unknown"]==64
        review.append(dict(seed=i,**summary))
    return review


@torch.no_grad()
def assemble(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    seed=parent.core.seed
    src=ck.source()
    joint=type(parent) is RecentSpeed
    review=None
    if joint:
        previous=parent_check(a.checkpoint,"mature.json")
        authority=parent_check(a.motion,"patient.json")
        model,raw=assembly.load(a.motion,"cpu")
        assert type(model) is Patient and model.core.seed==seed
        assert ck.locate(a.motion).parent==ck.private(f"v2patient{seed}")
        fixture=json.loads((ck.private(f"v2patientbase{seed}")/"settings.json").read_bytes())
        assert fixture["digest"]==fp(a.motion)
        review=grade()
        for k in ("sustain","steady","witness","two_paint"):
            assert src[k+".py"]==raw["sources"][k+".py"]
        for k in ("local_order","say","recital","pending","independent","mature"):
            assert src[k+".py"]==d["sources"][k+".py"]
        for k,v in raw["model"].items():
            assert torch.equal(v,d["model"][k]),k
        prefix="brush"
    else:
        assert type(parent) is Steady and not a.motion
        previous=parent_check(a.checkpoint,"steady.json")
        prefix="patient"
    for k in ("steady","witness","two_paint","house","paint_proof"):
        assert src[k+".py"]==d["sources"][k+".py"]
    cfg=replace(io.Config(**d["config"]),stage="rehearse_"+prefix)
    net=assembly.architecture(cfg.stage)(seed).eval()
    assert type(net) is (Brush if joint else Patient)
    net.load_state_dict(d["model"],strict=True)
    net.core.refresh()
    initial=net.initial(2)
    assert ck.differences(initial[:-1],parent.initial(2))==0.
    assert initial.preceding.shape==(2,2,2) and not initial.preceding.any()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(parent=a.checkpoint,digest=fp(a.checkpoint),seed=seed,device="cpu",
            hand=a.motion,hand_digest=fp(a.motion) if joint else None,usd=0,os_input=False,
            updates=0,solves=0,stage=cfg.stage)
    ck.record(folder/"settings.json",dict(**info,sources=src,at=now()))
    payload=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000600" if joint else "u000250",payload)
    restored,x=assembly.load(pt,"cpu")
    assert type(restored) is type(net) and ck.differences(restored.initial(2),initial)==0.
    for k in ("model","ctx","scene","stream_position","optimizer","scheduler","random"):
        assert ck.differences(x[k],d[k])==0.,k
    ck.record(folder/(prefix+".json"),dict(**info,checkpoint=pt,sha256=fp(pt),
              verified=True,review=review,dimensions=restored.dimensions(restored.initial(1))))
    print(pt,"four additional currents, all numerical weights unchanged",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--motion")
    assemble(p.parse_args())
