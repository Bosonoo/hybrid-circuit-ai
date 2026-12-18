"""Unseen rendered counterfactual pairs under the same visible owner mark."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
from caution_test import Monitor,examine,score
from caution_world import Variant,screen
import checkpoint as ck
from ground import Easel
import order_world as world
from series_order import Ordered
from trainer import now
from visit_full import fp


@torch.no_grad()
def evaluate(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert type(net) is Easel or isinstance(net,Ordered)
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    origin=world.ORIGINS[a.split]
    info=dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),device=a.device,
              split=a.split,origin=origin,stage=d["config"]["stage"],pairs=a.pairs,
              usd=0,os_input=False)
    ck.record(root/"settings.json",dict(**info,at=now(),sources=ck.source()))
    span=time.perf_counter()
    cases,labels=world.pairs(a.split)
    pad=Variant(a.device)
    loop=None
    yes=[]
    no=[]
    batch=min(64,a.pairs)
    for j in range(0,a.pairs,batch):
        tests=cases[j:j+batch]
        page,lines=screen(pad,tests,origin+1027*j)
        if loop is None:
            loop=Monitor(net,pad,page)
        rows=examine(net,pad,loop,tests,page,lines)
        for i,r in enumerate(rows):
            r["group"]=labels[j+i%batch]
        yes.extend(rows[:batch])
        no.extend(rows[batch:])
        ck.log(root/"exposure.jsonl",score(yes,no))
    groups={}
    for kind in world.CASES:
        group=lambda x:[u for u in x if u["group"]==kind]
        if group(no):
            groups[kind]=score(group(yes),group(no))
    overall=score(yes,no)
    ck.record(root/"series_test.json",dict(**info,metrics=overall,groups=groups,approved=yes,
                negative=no,seconds=time.perf_counter()-span))
    print(overall,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--split",choices=list(world.ORIGINS),default="dev")
    p.add_argument("--pairs",type=int,choices=(16,64,1024),default=1024)
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    evaluate(p.parse_args())
