"""Course factorial on the frozen DOVETAIL architecture, including 100-step restore."""
from pathlib import Path
import time
import json
import argparse
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dovetail_train import (runner,directory,signature,digest,store,setup,ordering,train,restore,
                            digest_array,stimuli,vector,targets,verify_deck,BODIES)
from dovetail_run import matrix,row_replay,prefixes,save,CONDITIONS
from dovetailr_cases import COURSES,examples,PANELS,practice,audit,SALT
from dovetail_cases import EPISODES

LATCH="ef4aaae7027f211764f23e61172d871ca30c7fa4db3bbef5b50d5ca8552a92cd"
MODE="both"


def location(root,f,i):
    return root/("v2dovetailr"+f+str(i))


def check(file,data):
    if not file.is_file():
        store(file,data)
    assert json.loads(file.read_bytes())==data


def sources():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("dovetailr_fit","dovetailr_cases","dovetail_run","dovetail_sense","dovetail_train")}


def setting(baseline,kind,deck):
    assert kind in COURSES and signature(deck)==LATCH
    return dict({**baseline,"course":deck[kind]},control=signature(baseline),revised=LATCH,
              lesson=kind,variation=SALT,revisions=sources(),original=baseline["course"]["sha256"])


def check_optical(meta):
    for a,b in (("before","between"),("broad","joint")):
        left,right=meta[a],meta[b]
        assert left["n"]==right["n"]==3072 and left["messages"]==right["messages"]==4800
        assert left["contacts"]==right["contacts"]
        assert left["data"]!=right["data"]


def evaluate_from(baseline,fits):
    return dict(earlier=signature(baseline),science=LATCH,readouts={k:v["weights"] for k,v in fits.items()},
             sources=sources(),panels=list(PANELS),arms=list(CONDITIONS),mode=MODE)


def learn(dest,base,actor,bank,i,kind,deck):
    cfg=setting(base,kind,deck)
    place=dest/kind
    place.mkdir(exist_ok=True)
    check(place/"settings.json",cfg)
    if not (place/MODE/"result.json").is_file():
        rows=practice(kind)
        mark=time.monotonic()
        x,light=stimuli(actor,bank,"course",rows)
        p=place/"practice.json"
        data=signature(cfg)
        assert light["messages"]==4800 and light["n"]==3072
        if p.exists():
            v=json.loads(p.read_bytes())
            assert data==v["header"] and light==v["light"]
        else:
            store(p,dict(header=data,light=light,seconds=time.monotonic()-mark))
        print(kind,"read",light["messages"],light["contacts"],round(time.monotonic()-mark,1),flush=True)
        train(place,MODE,i,x,targets(rows),data,ordering(i))
        assert digest_array(x)==light["data"]
    net,result=restore(place,MODE,i,signature(cfg))
    return net,result,json.loads((place/"practice.json").read_bytes())["light"]


def geometry(name):
    return "delay" if name=="twice" else name


@torch.no_grad()
def run_check(folder,actor,bank,cfg,models):
    proof=signature(cfg)
    folder.mkdir(exist_ok=True)
    check(folder/"settings.json",cfg)
    for name in PANELS:
        file=folder/(name+".json")
        if not file.exists():
            mark=time.monotonic()
            panel=geometry(name)
            data=examples(name)
            x,scan=stimuli(actor,bank,panel,data)
            paired=panel in EPISODES
            delta=prefixes(x,paired)
            results={}
            for kind,net in models.items():
                arms,trace,primary=matrix(net,x,paired)
                check0=row_replay(actor,bank,net,panel,data,primary)
                p=folder/(name+"_"+kind+".npz")
                save(p,trace)
                results[kind]=dict(**check0,trace=digest(p),conditions=list(arms))
                assert digest_array(vector(net))==cfg["readouts"][kind]
            store(file,dict(settings=proof,panel=name,geometry=panel,modes=results,exposure=scan,
                     shared=digest_array(x),max_shared=delta,seconds=time.monotonic()-mark))
        v=json.loads(file.read_bytes())
        assert v["settings"]==proof and v["panel"]==name and set(v["modes"])==set(COURSES)
        for kind in COURSES:
            assert v["modes"][kind]["trace"]==digest(folder/(name+"_"+kind+".npz"))
        print("checked",name,round(v["seconds"],2),flush=True)
    check(folder/"result.json",dict(settings=proof,panels={k:digest(folder/(k+".json")) for k in PANELS}))


def run(root,f,i):
    lock=audit()
    assert signature(lock)==LATCH
    actor,bank,source=runner(root,f,i)
    n=sum(q.numel() for layer in actor.net.initial(1) for q in layer)
    base=setup(f,i,source,n)
    ref=directory(root,f,i)
    assert base==json.loads((ref/"settings.json").read_bytes())
    old=json.loads((ref/MODE/"result.json").read_bytes())
    assert old["stamp"]==signature(dict(settings=signature(base),mode=MODE))
    out=location(root,f,i)
    out.mkdir(exist_ok=True)
    models={}
    fits={}
    light={}
    for kind in COURSES:
        a,b,c=learn(out,base,actor,bank,i,kind,lock)
        assert b["schedule"]==old["schedule"] and b["start"]==old["start"]
        models[kind],fits[kind],light[kind]=a,b,c
    check_optical(light)
    config=evaluate_from(base,fits)
    run_check(out/"check",actor,bank,config,models)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=BODIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    run(a.root,a.family,a.seed)
