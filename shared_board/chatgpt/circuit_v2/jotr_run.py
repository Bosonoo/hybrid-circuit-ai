"""Execute one fixed JOTR model. All saved outputs are private by default."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import time
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,store,assign
from book_cell import count
from galley_run import Reader
from jot_cases import stamp
from jotr_tune import FAMILIES,STEPS,compare,fresh
from jot_trial import experiment
from jot_cell import Clerk
from keyway_world import atlas
from keyway_run import source
from waymark_run import retain,dump

from jot_run import trial

CODE=("jot_run","jotr_run","jot_trial","jot_cases","jot_cell","jot_world","galley_cell","keyway_cell",
      "keywayr_cell","keyway_world","galley_run","galley_measure","waymark_run","book_reply")


def actor_for(root,arm,i,trained):
    a=Clerk(root,arm+str(i))
    path,cfg,ready=fresh(root,arm,i)
    assert a.proof["speech"]==cfg["origin"]
    prior=ready["sha256"]
    wanted=prior
    assert trained
    if trained:
        folder=root/("v2jotrtune"+arm+str(i))
        result=json.loads((folder/"result.json").read_bytes())
        assert result["proof"]["same"] and result["updates"]==STEPS
        assert result["config"]["origin"]==prior and result["config"]["test"]==stamp()
        path=folder/"parameters.f32"
        wanted=result["sha256"]
    assert digest(path)==wanted and path.stat().st_size==4*a.proof["trained"]
    a.net.requires_grad_(True)
    try:
        assert count(a.net)==cfg["count"]
        assign(path,a.net)
    finally:
        a.net.requires_grad_(False)
    assert compare(a.net)==wanted
    a.proof.update(speech=wanted,update=STEPS if trained else 1200,parent_file=prior,
                   joint=sha256((a.proof["net"]+wanted).encode()).hexdigest())
    reader=Reader(root/"v2books/edition1/alphabet.json",a.net,i)
    return a,reader


def run(root,arm,i,trained):
    tag=arm+str(i)
    folder=root/("v2jotr"+("trained" if trained else "before")+tag)
    folder.mkdir(exist_ok=True)
    actor,reader=actor_for(root,arm,i,trained)
    bank,proof=atlas(root)
    cfg=dict(run=tag,seed=i,group=arm,bank=proof,after=trained,test=stamp(),
             **actor.proof,code={s:source(s) for s in CODE})
    receipt=folder/"settings.json"
    if receipt.exists():
        assert json.loads(receipt.read_bytes())==cfg
    else:
        store(receipt,cfg)
    jobs=[("desk",lambda:trial(actor,bank,folder))]
    if trained:
        jobs.append(("old",lambda:retain(root,folder,actor,reader,tag)))
    for name,job in jobs:
        p=folder/(name+".json")
        if not p.exists():
            t=time.monotonic()
            data=job()
            data.update(seconds=time.monotonic()-t,settings=digest(receipt))
            store(p,data)
            print(tag,name,round(data["seconds"],2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=tuple(FAMILIES))
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--trained",action="store_true",required=True)
    options=cli.parse_args()
    run(options.root,options.family,options.seed,options.trained)
