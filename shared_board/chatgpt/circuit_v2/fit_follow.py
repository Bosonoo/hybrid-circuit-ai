"""Fit the contact after the last labelled letter. No new histories."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import hashlib
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F
import assembly
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
from fit_voice import miniatures,teacher,chunks,Phase,signal,RIDGE,PLACES
from follow import Follow,VOCAB
from trainer import now
from visit_full import fp,write


def lesson(rail,expected):
    gate=Phase()
    symbols=set()
    digest=hashlib.sha256()
    count=0
    total=0
    for i,course in enumerate(miniatures()):
        state=rail.initial(len(course[0]))
        for rows,n in teacher(*course):
            following=False
            for inp,place,target in chunks(rows,n):
                digest.update(inp.numpy().tobytes())
                count+=inp.numel()
                previous=state.v4
                state,_,last=rail(torch.zeros(*inp.shape,160),state,inp,torch.ones_like(inp,dtype=torch.bool))
                before=torch.cat((previous[:,None],last[:,:-1]),1)
                features=signal(before,last,F.one_hot(inp,VOCAB).float())
                # Only a practice-time event label. No counter, position,
                # target, reset or terminal symbol is passed to the circuit.
                if following:
                    assert n==PLACES and inp.shape[1]>=2 and target is None
                    gate.learn(features[:,:1],0)
                    symbols.update(inp[:,1].tolist())
                    total+=len(inp)
                    features=features[:,1:]
                gate.learn(features,None)
                following=place==PLACES-1
            assert not following
        if i%4==0 or i==24:
            print(i+1,count,total,flush=True)
    assert len(symbols)==1 and digest.hexdigest()==expected["teacher_digest"]
    assert count==sum(gate.samples)==expected["ticks"]
    assert total==gate.samples[1]==expected["letters"][-1]["n"]
    w,b,reg=gate.solve()
    addon={"core.follow.weight":w[:1].clone(),"core.follow.bias":b[:1].clone(),
           "core.next_port":torch.tensor(sorted(symbols),dtype=torch.long)}
    note=dict(ticks=count,positive=total,negative=gate.samples[0],column=sorted(symbols),
            teacher=digest.hexdigest(),penalty=reg)
    return addon,note


@torch.no_grad()
def fit(a):
    torch.set_num_threads(1)
    start=time.perf_counter()
    prior=parent_check(a.checkpoint,"voice.json")
    seed=prior["seed"]
    source=parent_check(prior["checkpoint_parent"],"dock.json")
    assert source["seed"]==seed and source["sha256"]==prior["source"]
    history=json.loads((ck.locate(a.checkpoint).parent/"practice.json").read_bytes())
    assert history["teacher_digest"]==prior["teacher"]
    net,base=assembly.load(prior["checkpoint_parent"],"cpu")
    piece,d=assembly.load(a.checkpoint,"cpu")
    assert all(torch.equal(x,d["model"][k]) for k,x in base["model"].items())
    cfg=replace(Config(**d["config"]),stage="rehearse_follow")
    src=ck.source()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(stage=cfg.stage,seed=seed,checkpoint_parent=a.checkpoint,source=prior["sha256"],
        dock=prior["checkpoint_parent"],dock_sha=source["sha256"],steps=0,ridge=RIDGE,device="cpu",
        solves=1,labels="one extra position, teacher current after the third letter",usd=0.,os_input=False)
    ck.record(folder/"settings.json",dict(**meta,sources=src,config=asdict(cfg),at=now()))
    extra,result=lesson(net.core,history)
    assert not set(d["model"])&set(extra) and all(torch.isfinite(v).all() for v in extra.values())
    pt=write(folder,"u001000",dict(d,model={**d["model"],**extra},config=asdict(cfg),
             stamp=cfg.stamp(),sources=src,assembly=meta))
    revised,after=assembly.load(pt,"cpu")
    assert type(revised) is Follow
    assert all(torch.equal(x,after["model"][k]) for k,x in d["model"].items())
    before=piece.initial(2)
    dims=revised.dimensions(revised.initial(2))
    assert dims["state"]==prior["dimensions"]["state"]
    delta=dims["additions"]-prior["dimensions"]["additions"]
    assert delta==extra["core.follow.weight"].numel()+1
    field=torch.zeros(2,1,160)
    assert ck.differences(before,revised.initial(2))==0.
    gap=ck.differences(piece.core(field,before.charges),revised.core(field,before.charges))
    assert gap==0.
    ck.record(folder/"follow.json",dict(**meta,**result,dimensions=dims,added=delta,
              checkpoint=pt,sha256=fp(pt),gap=gap,verified=True,elapsed=time.perf_counter()-start))
    print(seed,delta,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    fit(p.parse_args())
