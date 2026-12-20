"""Original and revised fits on the same held scenes. Silent replays stay local."""
import time
import sys
import argparse
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from almanacr_cases import PANEL,ALL,EXTRA,PAD,TASKS,panel,sign
from almanacr_train import restore,FAMILIES,load,store,digest,signature,verify_parent
from almanac_run import (restore as baseline,observe,comparisons,physical,save_trace,settings as prior,
                         ARMS,ACTIONS,receipt,electrodes)


def settings(old,current):
    keys=("almanacr_run","almanacr_cases","almanacr_train","almanac_run")
    return dict(old=old,new=current,versions={k:receipt(k) for k in keys},
       cases={k:sign(panel(k)) for k in ALL},pads=list(PAD))


def examination(actor,atlas,devices,data,expected):
    t=time.monotonic()
    x,info=observe(actor,atlas,data,True)
    assert info["restored"]==288
    tests={k+"_"+arm:comparisons(net,x,electrodes(actor),arm)
           for k,nets in devices.items() for arm,net in nets.items()}
    if expected:
        assert info==expected["sense"]
        for arm in ARMS:
            assert tests["old_"+arm]==expected["receipts"][arm]
    return dict(sense=info,answers=tests,seconds=time.monotonic()-t,reference=int(bool(expected)))


def pad(actor,atlas,data,signals,where):
    t=time.monotonic()
    records=[]
    log=[]
    for d,replies in zip(data,signals,strict=True):
        for task in ACTIONS:
            trace,row=physical(actor,atlas,d,replies[TASKS.index(task)],task)
            records.append(dict(index=d["index"],task=task,**row))
            log.append(trace)
    return dict(inputs=sign(signals),rows=records,series=save_trace(where,log),seconds=time.monotonic()-t)


@torch.inference_mode()
def run(root,family,i):
    tag=family+str(i)
    reference=root/("v2almanac"+tag)
    old,first,heads,base=baseline(root,family,i)
    origin=prior(base,heads)
    assert origin==load(reference/"settings.json")
    del old
    actor,atlas,nets,cfg=restore(root,family,i)
    assert np.array_equal(first,atlas) and all(base[k]==cfg[k] for k in base if k not in ("code","lock"))
    folder=root/("v2almanacr"+tag)
    folder.mkdir(exist_ok=True)
    info=settings(origin,prior(cfg,nets))
    if not (folder/"settings.json").exists():
        store(folder/"settings.json",info)
    assert load(folder/"settings.json")==info
    stamp=signature(info)
    saved={}
    for name in ALL:
        data=panel(name)
        path=folder/(name+".json")
        if not path.exists():
            old_doc=load(reference/(name+".json")) if name in PANEL else None
            rec=examination(actor,atlas,dict(old=heads,new=nets),data,old_doc)
            verify_parent(actor,cfg)
            store(path,dict(stamp=stamp,name=name,**rec))
        block=load(path)
        assert block["stamp"]==stamp and block["sense"]["course"]==sign(data)
        saved[path.stem]=digest(path)
        print(family,i,name,round(block["seconds"],1),flush=True)
        if name not in PAD:
            continue
        for key,z in block["answers"].items():
            target=folder/(name+"_"+key+"_pad.json")
            if not target.exists():
                rec=pad(actor,atlas,data,z["answer"],target.with_suffix(".private"))
                verify_parent(actor,cfg)
                store(target,dict(stamp=stamp,name=name,key=key,**rec))
            proof=load(target)
            assert proof["stamp"]==stamp and proof["series"]==digest(target.with_suffix(".private"))
            if key.startswith("old_") and name=="familiar":
                prev=load(reference/("pad_"+key[4:]+".json"))
                assert proof["series"]==prev["series"] and proof["rows"]==prev["rows"]
            saved[target.stem]=digest(target)
    record=folder/"complete.json"
    if not record.exists():
        store(record,saved)
    assert load(record)==saved


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
