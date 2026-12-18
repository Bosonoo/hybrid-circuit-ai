"""Verify the empty starting memory and preserve every learned parameter."""
from dataclasses import asdict,replace
from pathlib import Path
import json
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_memory import archive
from analog import Analog,D,Direct16,Direct40
import assembly
import checkpoint as ck
from chipview import Hush
import contract as io
from trainer import now
from visit_full import fp,write


@torch.no_grad()
def fit(a):
    origin,d=assembly.load(a.checkpoint,"cpu")
    assert type(origin) is Hush
    src=ck.source()
    for mod in ("chipview","house","assent","prism","alias_memory","weave","word_contact",
                 "twin","duet","rimlight","contract","sensor"):
        assert src[mod+".py"]==d["sources"][mod+".py"],mod
    proof=json.loads((ck.locate(a.checkpoint).parent/"chip.json").read_bytes())
    assert proof["verified"] and proof["sha256"]==fp(a.checkpoint)
    assert archive(d["ctx"]["live"]).shape[1:]==(24,90)
    assert not archive(d["ctx"]["live"]).any()
    cfg=replace(io.Config(**d["config"]),stage="rehearse_direct"+str(a.count))
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(parent=a.checkpoint,digest=fp(a.checkpoint),seed=cfg.seed,records=a.count,
             per_record=D+1,active=(D+1)*a.count,capacity=2160,updates=0,solves=0,
             device="cpu",os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,config=asdict(cfg),at=now(),sources=src))
    obj=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    net,saved=assembly.load(pt,"cpu")
    assert type(net) is (Direct16 if a.count==16 else Direct40)
    assert isinstance(net.field,Analog) and net.field.n==a.count
    for k in ("ctx","scene","model","optimizer","scheduler","random","stream_position"):
        assert ck.differences(d[k],saved[k])==0.,k
    before,after=origin.initial(2),net.initial(2)
    assert ck.differences(before,after)==0.
    record=dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=net.dimensions(after))
    ck.record(folder/"analogue.json",record)
    print(pt,record["active"],record["dimensions"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--count",type=int,choices=(16,40),required=True)
    cli.add_argument("--name",required=True)
    fit(cli.parse_args())
