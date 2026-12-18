"""Calibrate the delay response using old frames and motor loss only."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from afterimage import Afterimage,Studio40,delayed
from analog import Direct40
import assembly
import checkpoint as ck
from chipview import Hush
import contract as io
import late_light as lab
from trainer import now
from visit_full import fp,write


def fit_peak(samples):
    # Peak enable per episode, measured where the exposure is saturated.
    # The least-squares target is the negative gap to <= -4 logit.
    # Protect a gate that is already more inhibited than the lesson target.
    z=torch.logit(samples[:,:,0],eps=1.e-6)
    eligible=delayed(samples[:,:,6],samples[:,:,5]<.5)
    peaks=z.masked_fill(eligible<.999,-torch.inf).amax(1)
    assert peaks.isfinite().all()
    objective=(-4.-peaks).clamp_max(0.)
    w=objective.double().mean()
    return w.item(),dict(n=len(samples),eligible=int((eligible>=.999).sum()),
        minimum=float(peaks.min()),maximum=float(peaks.max()),target=-4.,
        loss_before=float(objective.square().mean()),loss_after=float((objective-w).square().mean()))


@torch.no_grad()
def fit(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is (Direct40 if a.transfer else Hush)
    seed=parent.core.seed
    src=ck.source()
    for mod in ("sensor","page","contract","weave","house","assent","chipview","rimlight","fine"):
        assert d["sources"][mod+".py"]==src[mod+".py"],mod
    key="analogue" if a.transfer else "chip"
    proof=json.loads((ck.locate(a.checkpoint).parent/(key+".json")).read_bytes())
    assert proof["verified"] and proof["sha256"]==fp(a.checkpoint)
    cls=Studio40 if a.transfer else Afterimage
    stage="rehearse_studio40" if a.transfer else "rehearse_afterimage"
    cfg=replace(io.Config(**d["config"]),stage=stage)
    model=cls(seed).eval()
    missing,extra=model.load_state_dict(parent.state_dict(),strict=False)
    assert missing==["persistence"] and not extra
    model.core.refresh()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),origin=lab.TRAIN,
            arm=stage,transfer=a.transfer,solves=int(not a.transfer),updates=0,
            device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),config=asdict(cfg),sources=src))
    if a.transfer:
        base,u=assembly.load(a.transfer,"cpu")
        assert type(base) is Afterimage and base.core.seed==seed
        record=json.loads((ck.locate(a.transfer).parent/"temporal.json").read_bytes())
        assert record["verified"] and record["sha256"]==fp(a.transfer)
        for k,v in d["model"].items():
            assert torch.equal(v,u["model"][k]),k
        weight=base.persistence.item()
        training=dict(n=0,from_sha=fp(a.transfer))
    else:
        samples=lab.measure(parent,lab.TRAIN,16,True)
        weight,training=fit_peak(samples)
        ck.record(folder/"practice.json",dict(info=info,measure=training,ticks=samples.tolist()))
    model.persistence.fill_(weight)
    obj=dict(d,stamp=cfg.stamp(),config=asdict(cfg),model=model.state_dict(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is cls
    for k in ("ctx","model","optimizer","scheduler","random","scene","stream_position"):
        assert ck.differences(saved[k],obj[k])==0.,k
    for k,v in d["model"].items():
        assert torch.equal(v,saved["model"][k]),k
    trial=lab.audit(restored,lab.OTHER)
    actual=dict(**info,checkpoint=pt,verified=True,sha256=fp(pt),practice=training,
             gain=float(model.persistence[0]),dimensions=restored.dimensions(restored.initial(1)),
             test=trial)
    ck.record(folder/"temporal.json",actual)
    print(pt,weight,{k:(s["raw"],s["unadjusted"],s["max_enable"],s["writes"])
           for k,s in trial["summary"].items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--transfer")
    fit(p.parse_args())
