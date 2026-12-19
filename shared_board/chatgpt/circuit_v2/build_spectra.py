"""Freeze the single AXIS comparison and check its complete predecessor."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from build_lantern import ae,assembly,ck,compare,Config,parent_check,release,now,fp,write,Halo
from folio_origin import lesson
from fit_comparison import read
from spectra import Spectra,transplant
import band_scores


def donor(seed):
    path=ck.private("v2axisinherit"+str(seed))/"axis.json"
    count=band_scores.audit(path,"axis")
    assert count["seed"]==seed and count["method"]=="inherit" and count["passed"]
    ref=band_scores.report.read(path.relative_to(band_scores.report.DATA))
    assert ref["parent"]==f"v2open{seed}/u001000.pt" and ref["source"]==fp(ref["parent"])
    d=read(ref["checkpoint"],"cpu")
    assert d["step"]==1000 and d["practice"]==ref["practice"] and d["digest"]==ref["digest"]
    return d["state"],dict(checkpoint=ref["checkpoint"],sha256=ref["sha256"],seed=seed,steps=d["step"],
           practice=d["practice"],parameters=ref["parameters"],axis=ref["axis"],verified=True)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    original=parent_check(a.checkpoint,"halo.json")
    lesson(original,parent_check)
    base,d=assembly.load(a.checkpoint,"cpu")
    seed=base.core.seed
    assert type(base) is Halo and original["seed"]==seed
    start=time.perf_counter()
    voice,record=donor(seed)
    cfg=replace(Config(**d["config"]),stage="rehearse_spectra")
    parameters=transplant(d["model"],voice)
    assert sum(v.numel() for v in voice.values())==39140
    parent=base.voice.state_dict()
    assert ck.differences(parent,{k:voice[k] for k in parent})>0.
    # Validate before serialising. This also checks the old language path.
    model=Spectra(seed).eval()
    model.load_state_dict(parameters,strict=True)
    model.core.refresh()
    dims=model.dimensions(model.initial(1))
    info=dict(seed=seed,stage=cfg.stage,source=original["sha256"],checkpoint_parent=a.checkpoint,
              voice=record,thresholds=original["thresholds"],device="cpu",os_input=False,
              added=3,updates=0,usd=0.)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=ck.source()))
    path=write(folder,"deploy",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=parameters))
    model,_=assembly.load(path,"cpu")
    assert type(model) is Spectra and ck.differences(voice,model.voice.state_dict())==0.
    assert torch.equal(model.voice.unit(),torch.tensor(record["axis"]))
    old=base.state_dict()
    outside={k:old[k] for k in old if not k.startswith("voice.")}
    actual={k:v for k,v in model.state_dict().items() if not k.startswith("voice.")}
    assert ck.differences(outside,actual)==0.
    control=compare(base,model)
    rows=ae.fixtures(model,seed,a.checkpoint)
    ck.record(folder/"fixture.json",rows)
    metric=dict(**info,checkpoint=path,sha256=fp(path),verified=True,check=control,dimensions=dims,
             outside_gap=0.,voice_gap=0.,legacy=sum(r["said"]==r["wanted"] for r in rows),
             lost=sum(r["loss"] for r in rows),seconds=time.perf_counter()-start)
    print(seed,control,dims["additions"],dims["trainable"],metric["legacy"],metric["lost"],flush=True)
    assert metric["legacy"]==12 and not metric["lost"]
    assert lesson(metric,parent_check)==lesson(original,parent_check)
    ck.record(folder/"spectra.json",metric)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    run(cli.parse_args())
