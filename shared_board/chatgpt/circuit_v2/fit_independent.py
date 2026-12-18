"""Separate the two paint requests with all numerical weights identical."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import assembly
import checkpoint as ck
import contract as io
from trainer import now
from pending import Pending
from visit_full import fp,write
from independent import Independent


def derive(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Pending
    source=ck.source()
    for mod in ("pending","recital","fit_pending","speak_light","paint_proof","witness","two_paint","word_clock"):
        assert d["sources"][mod+".py"]==source[mod+".py"],mod
    previous=json.loads((ck.locate(a.checkpoint).parent/"pending.json").read_bytes())
    assert previous["verified"] and previous["sha256"]==fp(a.checkpoint)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_independent")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(parent=a.checkpoint,digest=fp(a.checkpoint),seed=cfg.seed,device="cpu",
              usd=0,os_input=False,updates=0,solves=0,stage=cfg.stage)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=source))
    record=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=source,traces=info)
    pt=write(folder,"u000600",record)
    restored,x=assembly.load(pt,"cpu")
    assert type(restored) is Independent
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random","model"):
        assert ck.differences(x[k],d[k])==0.,k
    assert ck.differences(restored.state_dict(),parent.state_dict())==0.
    assert ck.differences(restored.initial(1),parent.initial(1))==0.
    ck.record(folder/"independent.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
                 dimensions=restored.dimensions(restored.initial(1))))
    print(pt,"identical initial state and all inherited coefficients",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    derive(p.parse_args())
