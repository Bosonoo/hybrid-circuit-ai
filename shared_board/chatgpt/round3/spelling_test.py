"""R3Z. Free continuations and interventions on the new spelling array alone."""
import argparse
import json
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spelling_cases import SEEDS,OTHER_SEEDS,GAPS,stories,retained
from spelling_train import (Player,factory,verify_fit,OUT,checksum,PARENT,LESSONS,CODE,COUNT,
                            BATCH,practice,signature)
from topic_release import factory as base,weights
from topic_session import converse
from transfer import signature as proof


def save(path,doc):
    path.parent.mkdir(exist_ok=True,parents=True)
    part=path.with_suffix(".part")
    part.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n",
                    encoding="utf8",newline="\n")
    part.replace(path)


def verify(seed,code=CODE,steps=COUNT):
    verify_fit(seed,PARENT,LESSONS)
    rows=[]
    for f in "CG":
        tag=f+str(seed)
        row=json.loads((OUT/code/(tag+"_fit.json")).read_text())
        assert row["tag"]==tag and row["seed"]==seed
        assert row["steps"]==steps and row["batch"]==BATCH and row["groups"]==30
        assert row["practice"]==signature(practice(seed)) and row["records"]==5760
        assert row["initial"]!=row["final"] and max(row["check"])<3.e-5
        assert row["prior"]==json.loads((OUT/PARENT/(tag+"_input.json")).read_text())["final"]
        assert row["router"]==json.loads((OUT/"R3FR"/(tag+"_word.json")).read_text())["final"]
        assert sum(m["updates"] for m in row["curve"])==steps==row["curve"][-1]["step"]
        rows.append(row)
    assert all(rows[0][k]==rows[1][k] for k in ("practice","selection","targets","seen"))
    assert abs(rows[0]["parameters"]/rows[1]["parameters"]-1)<.01


def intervene(player,world,source=None):
    """Inspect the pre-question state, or replace the spelling array there.

    A read-only event count is confined to this examiner. The unmodified run
    never uses the count inside the model, which receives just raw messages.
    """
    model=player.net
    original=model.listen
    count=[0]*len(world)
    copy=torch.full_like(player.state[13],float("nan"))
    def capture(state,idx,raw):
        ids=idx.tolist()
        targets=[i for i in ids if count[i]==3]
        if targets:
            ix=torch.tensor(targets,device=model.dev)
            copy.index_copy_(0,ix,state[13].index_select(0,ix))
            if source is not None:
                state[13].index_copy_(0,ix,source.index_select(0,ix))
        for i in ids:
            count[i]+=1
        return original(state,idx,raw)
    model.listen=capture
    try:
        result,_=converse(player,world,details=True)
    finally:
        model.listen=original
    assert torch.isfinite(copy).all() and count==list(map(len,world))
    return result,copy


def test(player,world,raw):
    if raw:
        return dict(main=converse(player,world,details=True)[0])
    main,kept=intervene(player,world)
    n=len(world)//2
    part=[row[:4] for row in world]
    result=dict(main=main,distinct=int((kept[:n]!=kept[n:]).flatten(1).any(-1).sum()))
    for name,value in (("exchange",kept.roll(n,0)),("erase",torch.zeros_like(kept))):
        other,check=intervene(player,part,value)
        assert torch.equal(check,kept)
        for k in ("sentences","inputs","choices","limits"):
            assert [a[:3] for a in main[k]]==[a[:3] for a in other[k]]
        result[name]=other
    return result


@torch.inference_mode()
def run(seed,dev,code=CODE,steps=COUNT,build=factory,panels=retained,twins=stories,
        salts=SEEDS,others=OTHER_SEEDS):
    verify(seed,code,steps)
    shared=weights(seed)
    controls=panels(others)
    paired={f"{s}_{k}":twins(s,k) for s in salts for k in GAPS}
    stamps={k:proof(v) for k,v in {**controls,**paired}.items()}
    path=OUT/code/f"test_{seed}.json"
    doc=dict(seed=seed,proof=stamps)
    if path.exists():
        doc=json.loads(path.read_text(encoding="utf8"))
        assert doc["seed"]==seed and doc["proof"]==stamps
    for f in "CG":
        tag=f+str(seed)
        for raw in (True,False):
            key=f+("Y" if raw else "Z")
            model=base(tag,dev,source=shared) if raw else build(tag,dev,source=shared)
            identity=dict(ear=checksum(model.ear),selector=checksum(model.router),
                          bridge="" if raw else checksum(model.bridge))
            result=doc.setdefault(key,dict(identity=identity,retained={},pairs={}))
            assert identity==result["identity"]
            player=Player(model,64)
            for label,group in controls.items():
                if label in result["retained"]:
                    continue
                data,_=converse(player,group,boundaries=[6] if label=="two" else [],details=True)
                result["retained"][label]=data
                save(path,doc)
                print(seed,key,label,flush=True)
            del player
            player=Player(model,128)
            for name,group in paired.items():
                if name in result["pairs"]:
                    continue
                result["pairs"][name]=test(player,group,raw)
                save(path,doc)
                print(seed,key,name,flush=True)
            del player


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--seed",nargs="+",type=int,required=True)
    args=cli.parse_args()
    torch.set_num_threads(1)
    for seed in args.seed:
        run(seed,args.device)
