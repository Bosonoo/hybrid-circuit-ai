"""Correct a field name in the INKLING report. Same actor and saved records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import time
import torch
from inkling_run import (PARENTS,c,base,desk,task,read,store,signature,digest,settings,put,
        estimate,folder,fitting,short,trial,reference,finish)


def version():
    return dict(module="inkling_replay",sha256=digest(Path(__file__)),column="peak_value")


def measure(q,ref,w):
    actual=q["result"]
    projections=estimate(w,ref)
    take=projections["match"]
    assert q["planned"]==take
    assert actual["denied"]==ref["blocked"]
    return dict(**projections,used=int(take==actual["asks"]),
          possible=ref["inspect"] if take else ref["blocked"],
          correct=actual["ordinary"],no_view=ref["blocked"],inspect=ref["inspect"],
          possible_old=ref["correct"],old_seen=ref["seen"],peak_value=ref["peak"],
          match_level=ref["modes"]["normal_self"]["match"],
          other_level=ref["modes"]["normal_other"]["match"])


@torch.inference_mode()
def run(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    cfg=settings(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    put(p/"settings.json",cfg)
    put(p/"reports.json",version())
    learned=fitting(h,a,i,cfg)
    put(p/"fit.json",learned)
    w=learned["weights"]
    short_doc,_=short(h,a,i,w)
    put(p/"short.json",short_doc)
    print(a,i,phase,"practice",learned["names"],"short",short_doc["proof"],flush=True)
    if phase=="fit":
        return
    earlier,actors,tiles=base.construct(h,a,i)
    assert signature(earlier)==read(desk.folder(h,a,i)/"settings.json")["setup"]
    assert actors["own"].desk is not actors["deny"].desk
    assert actors["own"].net.writer is actors["deny"].net.writer
    # The denied contact retains the original driver for numerical replay.
    actors["own"].desk.current=c.install(w)
    desk.wiring.restrict(actors["own"].net.writer.field)
    world=cfg,actors,tiles,w
    records=[]
    info=[]
    for v in task.PANEL:
        for d in task.ROWS:
            pack=base.sources(h,a,i,v,d)
            refs=reference(h,a,i,v,d)
            for j in (task.COHORT if phase=="all" else task.PILOT):
                now=time.monotonic()
                r=trial(h,a,i,v,d,j,world,pack,refs[j],phase=="restart")
                sub=measure(r,refs[j],w)
                records.append(r)
                info.append(sub)
                print(phase,v,d,j,round(time.monotonic()-now,2),
                  r["planned"],r["result"]["ordinary"],r["result"]["strict"],flush=True)
    result=finish(cfg,records,info,short_doc)
    dest=p/("result.json" if phase=="all" else "pilot.json")
    if phase=="restart":
        assert read(dest)==result
        put(p/"restart.json",base.proof(p,cfg,records))
    else:
        put(dest,result)
    print(a,i,phase,result["totals"],result["evaluation"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("h",type=Path)
    ap.add_argument("a",choices=PARENTS)
    ap.add_argument("i",type=int,choices=(1,2,3))
    ap.add_argument("phase",choices=("fit",*task.STAGES))
    run(**vars(ap.parse_args()))
