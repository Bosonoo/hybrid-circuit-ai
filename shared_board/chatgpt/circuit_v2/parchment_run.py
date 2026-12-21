"""PARCHMENT. Restore the three frozen readers. Compare their decisions on the same writer."""
import argparse
import sys
from pathlib import Path
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parchment_fit import (folder,config,restore,save,actors,proof,sig,digest,read,
      LOCK,KINDS,PANELS,MODELS,sheets,PHASES,verify,THRESHOLD,check)
from parchment_cell import attach
from parchment_paths import branches,signal,same
from parchment_cases import READERS
from earmarkr_fit import folder as earlier

REPLAY=(0,7,11,15)


def state(h,a,i):
    p=folder(h,a,i)
    cfg=config(h,a,i)
    assert cfg==read(p/"settings.json")
    values=read(p/"result.json")
    assert values=={k:sig(check(p,k,cfg)) for k in KINDS}
    return dict(arm=a,seed=i,fit=sig(cfg),receipt=digest(p/"result.json"),locked=LOCK,
            interventions=sig([READERS,PHASES,PANELS,REPLAY]),threshold=THRESHOLD,
            code=digest(Path(__file__)))


def decide(menu):
    return menu.index(max(menu)) if max(menu)>=THRESHOLD else 2


def outputs(models,x,borrow):
    original=x["menu"]
    old=decide(original)
    assert old==x["original"] if "original" in x else old==x["route"]
    out={"base":dict(route=old,menu=original,logit=0.)}
    a=signal(x)
    for reader in READERS[1:]:
        if reader=="cross":
            view=a._replace(confidence=signal(borrow).confidence)
            model=models["signal"]
        else:
            view=a
            model=models[reader]
        values,z=model(view)
        menu=values[0].tolist()
        choice=decide(menu)
        assert abs(sum(menu)-1.)<1.e-5 and all(v>=0 for v in menu)
        assert menu[1:3]==original[1:3]
        if old in (1,2):
            assert menu==original
        out[reader]=dict(route=choice,menu=menu,logit=float(z[0]))
    return out


def choose(models,tree,peer):
    z=tree["choices"]
    replies=[]
    for j,x in enumerate(z):
        actions=outputs(models,x,peer["choices"][j])
        # Exchange only the nine currents between immediately paired memory states.
        if j<2:
            a=outputs(models,x,z[1-j])["cross"]
            b=outputs(models,z[1-j],x)["signal"]
            assert a==b
            actions["exchange"]=a
        replies.append(actions)
    transfer={k:outputs(models,x,peer["controls"][k]) for k,x in tree["controls"].items()}
    return dict(variants=replies,controls=transfer)


def match_first(p,panel,j,tree):
    if panel=="fresh":
        return
    path=p/"exam"/panel/("case%02d.json"%j)
    if not path.exists():
        return
    z=read(path)["variants"]["rms"][j%2]
    opened=z["first"]
    x=tree["start"]
    assert (x["answer"],x["live"],x["position"],x["accepted"])==(
            opened["answer"],opened["state"],opened["random"],opened["accepted"])
    q=tree["choices"]
    assert q[0]["direct"]==z["models"]["linked"]["direct"]
    assert tree["controls"]["read"]["reply"]==z["models"]["linked"]["chat"]
    assert q[2]["original"]==z["interrupted"]
    assert (q[2]["views"][0] if x["accepted"] else None)==z["view"]
    assert q[3]["direct"]==z["corrected"]


@torch.inference_mode()
def run(h,a,i,restart=False):
    p=folder(h,a,i)
    meta=state(h,a,i)
    cfg=read(p/"settings.json")
    dest=p/"exam"
    if restart:
        assert read(dest/"settings.json")==meta
    else:
        dest.mkdir(exist_ok=True)
        save(dest/"settings.json",meta)
    models={k:restore(p,k,cfg) for k in KINDS}
    base,atlas,_=actors(h,a,i)
    w=base["linked"]
    live=attach(w,models["signal"])
    def audit(w,raw,before,paper,menu,after,bills):
        current,memory=live.net.scan(raw,before,paper)
        assert same(after,memory)
        expected=menu if paper else models["signal"](bills)[0][0]
        assert torch.equal(current,expected)
    _,panels,seal=sheets(h)
    assert seal==LOCK
    evidence={}
    checks=0
    for panel,cases in panels.items():
        out=dest/panel
        out.mkdir(exist_ok=True)
        rows=[]
        proofs=[]
        for j,r in enumerate(cases):
            name=out/("case%02d.json"%j)
            key=sig([sig(meta),panel,j,r])
            if not name.exists() and not restart:
                started=time.monotonic()
                data=branches(w,atlas,r,i,j,panel,audit if j in REPLAY else None)
                save(name,dict(stamp=key,j=j,seconds=time.monotonic()-started,tree=data))
            record=read(name)
            assert (record["stamp"],record["j"])==(key,j)
            tree=record["tree"]
            match_first(earlier(h,a,i),panel,j,tree)
            if restart and j in REPLAY:
                assert branches(w,atlas,r,i,j,panel,audit)==tree
                checks+=1
            rows.append(tree)
            proofs.append(digest(name))
            if j%8==7:
                print(panel,j+1,"exam" if not restart else "checked",flush=True)
        answers=[choose(models,z,rows[(j+1)%len(rows)]) for j,z in enumerate(rows)]
        path=out/"choices.json"
        result=dict(receipts=proofs,settings=sig(meta),answers=answers)
        if not restart:
            save(path,result)
        assert read(path)==result
        evidence[panel]=digest(path)
    if not restart:
        save(dest/"result.json",evidence)
    else:
        assert read(dest/"result.json")==evidence and checks==len(PANELS)*len(REPLAY)
        save(dest/"restart.json",dict(results=digest(dest/"result.json"),checks=checks))


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("h",type=Path)
    q.add_argument("a",choices=MODELS)
    q.add_argument("i",type=int,choices=(1,2,3))
    q.add_argument("--restart",action="store_true")
    run(**vars(q.parse_args()))
