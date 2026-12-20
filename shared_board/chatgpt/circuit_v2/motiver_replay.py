"""Same MOTIVER panels, using the post-freeze loading fix. No fitting."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from motiver_run import (FAMILIES,FIRST,LOCK,PHASES,PANELS,lock,setup,restore,digest,signature,store,
                         settings as previous,load,held,decks,measure,menu,atomic)
from goal_load import replace


def settings(family,i,origin):
    cfg=previous(family,i,origin)
    if origin["phase"]=="after":
        for k in ("motiver_replay","goal_load"):
            cfg["runner"][k]=digest(Path(__file__).with_name(k+".py"))
    return cfg


@torch.inference_mode()
def run(root,family,i,phase,panels):
    setup("cpu",FIRST+i)
    assert lock()==LOCK
    if phase=="before":
        from motiver_run import run as original
        return original(root,family,i,phase,panels)
    actor,bank,proof=replace(restore,root,family,i,phase,"motiver")
    cfg=settings(family,i,proof)
    where=root/("v2motiver"+phase+family+str(i))
    where.mkdir(exist_ok=True)
    if not (where/"settings.json").exists():
        store(where/"settings.json",cfg)
    assert load(where/"settings.json")==cfg
    data=held()
    data.update(decks())
    for stage in panels:
        target=where/(stage+".json")
        trace=where/(stage+".npy")
        if target.exists():
            r=load(target)
            assert r["setup"]==signature(cfg)
            if r["trace"]:
                assert digest(trace)==r["trace"]
            continue
        tick=time.monotonic()
        tape=[]
        checksum=""
        extra={}
        if stage in ("opposed","held"):
            rows=[]
            for d in data[stage]:
                x,detail=measure(actor,bank,d)
                tape.append(x)
                rows.append(detail)
            acts=np.concatenate(tape)
            if not trace.exists():
                def save(path):
                    with path.open("xb") as out:
                        np.save(out,acts,allow_pickle=False)
                atomic(trace,save)
            assert np.array_equal(np.load(trace,allow_pickle=False),acts)
            checksum=digest(trace)
        else:
            rows,extra=menu(actor,bank,stage,data[stage])
        store(target,dict(stage=stage,setup=signature(cfg),seconds=time.monotonic()-tick,
                           trace=checksum,extra=extra,rows=rows))
        print(family,i,phase,stage,len(rows),round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("phase",choices=PHASES)
    p.add_argument("--panels",nargs="+",choices=PANELS,default=PANELS)
    a=p.parse_args()
    run(a.root,a.family,a.seed,a.phase,a.panels)
