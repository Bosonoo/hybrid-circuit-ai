"""Unforced one-turn notebook interventions on the final JOTR fits."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from jotlex_cases import FIELDS,exams,trace,signature,result,collapse,LIMIT
from jotr_tune import FAMILIES,readpack
from jotr_run import actor_for
from jot_trial import direct,decode
from galley_run import codes
from waymark_run import dump
from book_train import digest


from jotlex_run import judge,individual

@torch.inference_mode()
def run(root,arm,seed):
    actor,reader=actor_for(root,arm,seed,True)
    tag=arm+str(seed)
    out=root/("v2jotrlex"+tag)
    data,info=readpack(root,seed)
    rows=list(exams())
    exposures=trace(data.numpy(),reader.tokens)
    records=[]
    for start in range(0,len(rows),40):
        batch=rows[start:start+40]
        answers=judge(actor,reader,batch)
        records+=answers
        if start%160==0:
            k=(start//160*7)%len(batch)
            individual(actor,batch[k],answers[k])
    report=[result(r,exposures,reader.tokens,d) for r,d in zip(rows,records,strict=True)]
    main,cells=collapse(report)
    # Repeated, identical stimuli should cause identical free behaviour.
    which={}
    for r,d in zip(rows,records,strict=True):
        stimulus=(r["q"],r["page"])
        observed=(d["reply"],d["stop"],d["open"],d["back"])
        assert which.setdefault(stimulus,observed)==observed
    script={k:digest(Path(__file__).with_name(k+".py")) for k in
            ("jotlex_run","jotlex_cases","jotrlex_run","jotr_tune","jotr_run","jot_trial","book_reply","galley_run")}
    cfg=dict(run=tag,seed=seed,parameter=actor.proof["speech"],stream=info["sha256"],
             alphabet=info["alphabet"],script=script,limit=LIMIT,subjects=len(which),cases=signature(rows))
    blob=json.dumps(records,separators=(",",":"),allow_nan=False).encode()
    out.mkdir(exist_ok=True)
    doc=dict(settings=cfg,sha256=sha256(blob).hexdigest(),trace=signature(exposures),
             main=main,cells=cells,rows=report)
    dump(out/"replies.private",blob)
    dump(out/"result.json",json.dumps(doc,sort_keys=True,allow_nan=False).encode())
    print(tag,"distinct",len(which),main,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    ns=p.parse_args()
    run(ns.root,ns.arm,ns.seed)
