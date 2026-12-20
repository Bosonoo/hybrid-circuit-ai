"""STATIONERYR. The only variable is the practice wording on 96 trials."""
from pathlib import Path
import argparse
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from stationery_train import (FAMILIES,FIRST,UPDATES,BS,setup,signature,train,stimuli,
              restore as prior,raw_weights,digest,new,load,store)
from goal_load import replace,from_file
from stationeryr_cases import lesson,lock

LOCK="900c0c048b283fe12b6d2c96c8c76cf994734498c6ed08b0bbf4bb637c30aadc"


def plan(media,receipt):
    assert receipt["study"]=="media" and receipt["method"]=="select"
    assert receipt["train"]["holder"]==signature(media)
    assert receipt["settings"]==signature(media["recipe"])
    return dict(recipe=media["recipe"],control=signature(receipt),lock=LOCK,
         source={k:digest(Path(__file__).with_name(k+".py")) for k in
              ("goal_load","stationeryr_cases","stationeryr_train","stationery_train")})


def control(root,family,i):
    actor,bank,proof=replace(prior,root,family,i,"after","stationery")
    where=root/("v2stationeryfit"+family+str(i))
    cfg=plan(load(where/"settings.json"),load(where/"mediaselect.json"))
    assert proof["receipt"]==cfg["control"]
    return actor,bank,cfg,proof


def fit(root,family,i):
    setup("cpu",FIRST+i)
    assert lock()==LOCK
    actor,bank,cfg,proof=control(root,family,i)
    where=root/("v2stationeryrfit"+family+str(i))
    where.mkdir(exist_ok=True)
    path=where/"settings.json"
    if not path.exists():
        store(path,cfg)
    assert load(path)==cfg
    result=where/"pairedselect.json"
    if not result.exists():
        rows=list(lesson(i))
        start=time.monotonic()
        prior_sha=raw_weights(actor.net)
        x,m,meta=stimuli(actor,bank,"balanced",rows)
        meta.update(course=signature(rows),holder=signature(cfg),seconds=time.monotonic()-start)
        y=torch.tensor([r["intent"] for r in rows])
        record=train(where,new(i),(x,m,y),i,"paired","select",cfg["recipe"],meta)
        assert raw_weights(actor.net)==prior_sha
        store(result,record)
    check=load(result)
    assert check["settings"]==signature(cfg["recipe"]) and check["train"]["holder"]==signature(cfg)
    assert digest(where/"pairedselect.f32")==check["sha"]
    print(family,i,len(check["updates"]),check["train"]["units"],round(check["seconds"],2),flush=True)


def restore(root,family,i,phase):
    actor,bank,cfg,proof=control(root,family,i)
    if phase=="before":
        return actor,bank,proof
    assert phase=="after"
    where=root/("v2stationeryrfit"+family+str(i))
    assert load(where/"settings.json")==cfg
    doc=load(where/"pairedselect.json")
    assert doc["train"]["holder"]==signature(cfg) and doc["settings"]==signature(cfg["recipe"])
    actor.net.goal=from_file(i,where/"pairedselect.f32",doc["sha"])
    assert not any(p.requires_grad for p in actor.net.parameters())
    return actor,bank,dict(weights=doc["sha"],phase=phase,setup=signature(cfg),receipt=signature(doc))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    args=p.parse_args()
    fit(args.root,args.family,args.seed)
