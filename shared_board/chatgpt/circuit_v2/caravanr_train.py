"""CARAVANR. Change the visible words of the lessons with all labels and updates fixed."""
import argparse
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from caravan_train import (train,load,new,setup,prior,FAMILIES,signature,store,raw_weights,digest,
                           RULES,FIRST,stimuli,assign,settings as previous)
from caravanr_cases import audit,sign,training
from frieze_fit import receipt

LOCK="4b8ec5c684e7513e00d40f8afdfb20ad72c4a260dc9b64f0886731c2aa45b70d"


def settings(family,seed,origin):
    c=previous(family,seed,origin)
    c["lock"]=LOCK
    c["code"].update({n:receipt(n) for n in ("caravanr_cases","caravanr_train")})
    return c


def fit(root,family,seed):
    setup("cpu",FIRST+seed)
    assert sign(audit())==LOCK
    actor,bank,origin=prior(root,family,seed,"live")
    cfg=settings(family,seed,origin)
    path=root/("v2caravanrfit"+family+str(seed))
    path.mkdir(exist_ok=True)
    if not (path/"settings.json").is_file():
        store(path/"settings.json",cfg)
    assert load(path/"settings.json")==cfg
    data=None
    for method in RULES:
        tag="fresh"+method
        done=path/(tag+".json")
        if done.exists():
            doc=load(done)
            assert doc["settings"]==signature(cfg) and doc["sha"]==digest(path/(tag+".f32"))
            continue
        if data is None:
            t=time.monotonic()
            examples=list(training(seed))
            x,m,meta=stimuli(actor,bank,examples)
            y=torch.tensor([[d["intent"],d["traveller"],*d["order"]] for d in examples])
            meta.update(course=signature(examples),seconds=time.monotonic()-t)
            data=(x,m,y)
        record=train(path,new(seed),data,seed,"fresh",method,cfg,meta)
        print(family,seed,tag,record["sha"],round(record["seconds"],1),flush=True)
        store(done,record)
    assert raw_weights(actor.net.net)==origin["language"]["language"]["sha256"]
    assert raw_weights(actor.net.reader)==origin["hash"]


def restored(root,family,i,method):
    style='fresh'
    actor,bank,origin=prior(root,family,i,"live")
    cfg=settings(family,i,origin)
    path=root/("v2caravanrfit"+family+str(i))
    assert load(path/"settings.json")==cfg and method in RULES
    stamp=load(path/(style+method+".json"))
    assert stamp["settings"]==signature(cfg)
    g=new(i)
    f=path/(style+method+".f32")
    assign(f,g)
    assert digest(f)==raw_weights(g)==stamp["sha"]
    g.eval().requires_grad_(False)
    return actor,bank,g,dict(method=method,origin=origin,weights=stamp["sha"],settings=signature(cfg))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    fit(a.root,a.family,a.seed)
