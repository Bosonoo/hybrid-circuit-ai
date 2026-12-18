"""Offline V2INTERVAL diagnostic. No screen, keys or devices."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from fit_mature import parent_check
import interval as probe
from trainer import now
from visit_full import fp,write


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    net,d=assembly.load(a.checkpoint,"cpu")
    info=parent_check(a.checkpoint,"dock.json")
    assert info["verified"] and info["seed"]==net.core.seed and info["sha256"]==fp(a.checkpoint)
    assert d["config"]["stage"]=="rehearse_dock"
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(checkpoint=a.checkpoint,digest=fp(a.checkpoint),seed=net.core.seed,device="cpu",
              updates=0,schedules=probe.SCHEDULES,sources=probe.SOURCES,cues=probe.CUES,
              direct=True,usd=0.,os_input=False)
    ck.record(folder/"settings.json",dict(**meta,code=ck.source(),at=now()))
    start=time.perf_counter()
    records={k:probe.collect(net.core,k) for k in probe.SCHEDULES}
    score,w,b=probe.assess(records)
    pt=write(folder,"readout",dict(weight=w,bias=b,parent=meta["digest"]))
    data=dict(**meta,**score,parameters=pt,sha256=fp(pt),seconds=time.perf_counter()-start)
    json.dumps(data,allow_nan=False)
    ck.record(folder/"interval.json",data)
    for v in data["rows"]:
        if v["cue"]=="s":
            print(meta["seed"],v["schedule"],v["mode"],v["familiar"],v["long"],v["exact"],v["within"])
    print(data["passed"],data["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
