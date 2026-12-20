"""Probe the full small addition table and counterfactuals without weight updates."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,digest
from refrain_run import speaker,decode_batch
from refrain_load import fitted
from abacus_cases import CAP,mark,cases,grade,summaries,TEXT,N

FAMILIES=("briefbase","equalres","balladlarge")


def conditions():
    for i in (1,2,3):
        for family in FAMILIES:
            for mode in (("before","bare","once","four") if family=="balladlarge" else ("before","bare")):
                yield family,i,mode


def source():
    return {f:digest(Path(__file__).with_name(f+".py")) for f in
            ("abacus_cases","abacus_run","abacus_exposure","refrain_run","refrain_load",
             "book_reply","ribbon_direct","ribbon_port")}


def describe(q,p):
    return dict(task=q["task"],block=q["block"],left_value=q["left"],right_value=q["right"],
                tokens=len(p["ids"]),blocked=p["blocked"],end=p["reason"],
                hash=sha256(p["text"].encode()).hexdigest(),
                **grade(q,p["text"],p["reason"]))


@torch.inference_mode()
def run(root,family,i,mode):
    assert (family,i,mode) in conditions()
    tag=family+str(i)
    folder=root/("v2abacus"+mode+tag)
    folder.mkdir(exist_ok=True)
    source_exposure=root/("v2abacuscourse"+str(i))/"count.json"
    meta=json.loads(source_exposure.read_bytes())
    assert meta["deck"]==mark() and meta["identical"]==0
    if mode=="before":
        reader,port,proof=speaker(root,tag)
    else:
        reader,port,proof=fitted(root,tag,mode)
    assert reader.device.type=="cpu"
    cfg=dict(trial=mode,deck=mark(),mode="greedy",limit=CAP,batch=12,
        source=source(),audit=digest(source_exposure),parent=proof)
    settings=folder/"verified.json"
    if settings.exists():
        assert json.loads(settings.read_bytes())==cfg
    else:
        store(settings,cfg)
    data=list(cases())
    start=time.perf_counter()
    records=[]
    private=[]
    for j in range(0,N*len(TEXT),12):
        group=data[j:j+12]
        seq=[[0,1,*reader.tokens(r["prompt"]),3,2] for r in group]
        assert all(reader.decode(v[2:-2])==r["prompt"] for v,r in zip(seq,group,strict=True))
        state=reader.advance(seq)
        outputs,_=decode_batch(reader,state,port.mask,None,CAP,True)
        for q,p in zip(group,outputs,strict=True):
            records.append(describe(q,p))
            private.append(p)
        if (j+12)%360==0:
            print(tag,mode,j+12,sum(r["passed"] for r in records),round(time.perf_counter()-start,2),flush=True)
    detail=json.dumps(private,separators=(",",":"),ensure_ascii=True).encode()
    packet=folder/"answers.private"
    if packet.exists():
        assert packet.read_bytes()==detail
    else:
        with packet.open("xb") as fp:
            fp.write(detail)
    panels,pairs,decision=summaries(records)
    result=dict(model=tag,trial=mode,full=decision,panels=panels,pairs=pairs,details=records,
                seconds=time.perf_counter()-start,output=digest(packet),config=digest(settings))
    store(folder/"result.json",result)
    print(tag,mode,decision,[r["passed"] for r in panels],[r["joint"] for r in pairs],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
