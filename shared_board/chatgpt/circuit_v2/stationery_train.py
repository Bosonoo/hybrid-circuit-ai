"""One quarter writing choices. Every trainable value and optimiser setting matches MOTIVE."""
from pathlib import Path
from hashlib import sha256
import argparse
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from motive_train import (FAMILIES,FIRST,THRESHOLD,UPDATES,BS,setup,signature,train,stimuli,
               settings as plan,restored,raw_weights,digest,assign,new,load,store)
from stationery_cases import lock,lesson

LOCK="19b16b55d49e3f18ddfb828a98c4477a5e8a2185eeff21024ee3bb0ce462df5d"


def settings(family,i,proof):
    assert proof["study"]=="balanced" and proof["method"]=="select"
    cfg=plan(family,i,proof["origin"])
    assert signature(cfg)==proof["settings"]
    return dict(original=proof,recipe=cfg,lock=LOCK,
                source={k:digest(Path(__file__).with_name(k+".py")) for k in
                   ("stationery_cases","stationery_train","penname_cases")})


def fit(root,family,i):
    setup("cpu",FIRST+i)
    assert lock()==LOCK
    actor,bank,origin=restored(root,family,i,"balanced","select")
    where=root/("v2stationeryfit"+family+str(i))
    where.mkdir(exist_ok=True)
    cfg=settings(family,i,origin)
    path=where/"settings.json"
    if not path.exists():
        store(path,cfg)
    assert load(path)==cfg
    result=where/"mediaselect.json"
    if result.exists():
        assert load(result)["settings"]==signature(cfg["recipe"])
        assert digest(where/"mediaselect.f32")==load(result)["sha"]
        return
    examples=list(lesson(i))
    tick=time.monotonic()
    x,m,meta=stimuli(actor,bank,"balanced",examples)
    meta.update(course=signature(examples),holder=signature(cfg),seconds=time.monotonic()-tick)
    y=torch.tensor([r["intent"] for r in examples])
    old=raw_weights(actor.net)
    record=train(where,new(i),(x,m,y),i,"media","select",cfg["recipe"],meta)
    assert old==raw_weights(actor.net)
    store(result,record)
    print(family,i,len(record["updates"]),meta["units"],round(record["seconds"],2),flush=True)


def restore(root,family,i,phase):
    actor,bank,proof=restored(root,family,i,"balanced","select")
    cfg=settings(family,i,proof)
    where=root/("v2stationeryfit"+family+str(i))
    assert load(where/"settings.json")==cfg
    doc=load(where/"mediaselect.json")
    assert doc["train"]["holder"]==signature(cfg) and doc["settings"]==signature(cfg["recipe"])
    if phase=="after":
        src=where/"mediaselect.f32"
        assert digest(src)==doc["sha"]
        assign(src,actor.net.goal)
    else:
        assert phase=="before"
    own=raw_weights(actor.net.goal)
    assert own==(doc["sha"] if phase=="after" else proof["weights"])
    return actor,bank,dict(weights=own,phase=phase,setup=signature(cfg),receipt=signature(doc))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    fit(a.root,a.family,a.seed)
