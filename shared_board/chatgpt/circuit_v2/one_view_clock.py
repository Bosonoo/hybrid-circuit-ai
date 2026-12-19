"""Time FOLIO with and without within-tick optical sharing on synthetic frames."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import checkpoint as ck
import device_clock as dev
from one_view_check import models
from pinned_graph import Pair
from staging_clock import examples,WARM
from trainer import now
import wall_clock as wall


def stories(net,step,frame,cases):
    start=net.initial(1)
    for _ in range(WARM):
        _,_,start=step(frame,start)
    results=[]
    times=[]
    for scene in cases:
        trace=wall.Trace(step,net,False)
        result,span=wall.execute(scene,trace)
        assert result["ticks"]==wall.LENGTH
        results.append(result)
        times.extend(trace.latency)
    return results,wall.summary(times)


def setup(seed,root,compare):
    base,shared,info=models("folio",seed,"cuda")
    for stage in ("roundtrip","folio"):
        path=ck.private(compare)/(stage+str(seed)+".json")
        verified=json.loads(path.read_bytes())
        assert verified["identical"] and verified["stage"]==stage and verified["seed"]==seed
        if stage=="folio":
            assert all(verified[k]==v for k,v in info.items())
    cases,frame=examples(base,"large")
    steps={}
    for name,net in (("base",base),("shared",shared)):
        steps[name]=dev.Replay(net,frame)
    assert steps["base"].meta["state_bytes"]==steps["shared"].meta["state_bytes"]
    pair=Pair(*steps.values())
    state=base.initial(1)
    for _ in range(10):
        _,_,state=pair(frame,state)
    root.mkdir()
    ck.record(root/"prior.json",dict(**info,builds={k:v.meta for k,v in steps.items()},
              setup_checked=pair.rows,tensors=pair.count,bytes_equal=True))
    return base,frame,cases,steps


@torch.no_grad()
def run(a):
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    opts=dict(os_input=False,usd=0.,at=now(),previous=a.previous,device="cuda",indices=[0,2],
              ticks=2*wall.LENGTH,warm=WARM,updates=0)
    ck.record(root/"settings.json",dict(**opts,sources=ck.source()))
    audit=[]
    for seed in (1,2,3):
        folder=root/str(seed)
        base,obs,cases,steps=setup(seed,folder,a.previous)
        reference=None
        for order,name in enumerate(("base","shared","shared","base")):
            start=perf_counter()
            result,latency=stories(base,steps[name],obs,cases)
            seconds=perf_counter()-start
            if reference is None:
                reference=result
            ck.record(folder/f"time_{order}.json",dict(seed=seed,arm=name,order=order,
                              result=result,latency=latency,seconds=seconds))
            print(seed,order,name,round(seconds,2),latency["host"],flush=True)
            assert reference==result
        audit.append((folder,base,obs,cases,steps,reference))
    ck.record(root/"timed.json",opts)
    print("Timed passes ended. Starting the separate byte comparison.",flush=True)
    for folder,net,frame,pages,graphs,expected in audit:
        test=Pair(*graphs.values())
        observed,_=stories(net,test,frame,pages)
        assert observed==expected and test.rows==opts["ticks"]+WARM
        ck.record(folder/"audit.json",dict(result=observed,ticks=test.rows,tensors=test.count,identical=True))
        print(net.core.seed,test.rows,test.count,flush=True)
    ck.record(root/"one_view_clock.json",opts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--previous",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
