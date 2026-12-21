"""SAMEPAGE. Within-history wording contrasts and the counterfactual value of looking."""
from pathlib import Path
import argparse
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from earmarkr_run import (config as earlier,course,group,prepare,digest,LOCK,MODELS,TRIALS,
                          read,save,sig,folder as fitted)
from earmarkr_cases import CONTINUE,NEXT,OBJECTS
from earmark_run import bits,proof,line,visible,scene,policy,outcome

MESSAGES=NEXT[1]+CONTINUE
assert len(set(MESSAGES))==8


def folder(h,a,i):
    return fitted(h,a,i)/"samepage"


def config(h,a,i):
    base=fitted(h,a,i)/"exam"
    meta=earlier(h,a,i)
    assert read(base/"settings.json")==meta
    ref=base/"additional"/"result.json"
    assert read(ref)["stamp"]==sig(meta)
    return dict(arm=a,seed=i,study=LOCK,fit=sig(meta),source=digest(ref),
        prompts=sig(MESSAGES),n=TRIALS,repeats=len(MESSAGES),distraction=2,
        threshold=meta["gate"],temperature=meta["temperature"],version=str(torch.__version__),
        code={k:digest(Path(__file__).with_name(k+".py")) for k in (
           "samepage_run","earmarkr_run","earmarkr_fit","earmarkr_cases","earmark_run",
           "earmark_cell","notepad_course","surpriser_cell","daybook_cell","ownvoice_run")})


def slim(response):
    return {k:response[k] for k in ("route","text","exact","ended","state","random","menu")}


def contrasts(w,atlas,r,live,source):
    state,rng,text,opening=live
    assert source["first"]==opening
    def optical(msg,stage="check",file=False):
        return visible(w.desk,atlas,scene(r,stage),msg,file)
    before=source["models"]["linked"]
    aside,updated=w.net.scan(optical(r["aside"],"edit"),state,False)
    assert policy(aside)==before["aside"]
    item=opening["item"]
    target=line(r,item) if item>=0 else None
    permitted=opening["accepted"]
    pages=[]
    if permitted:
        peer=(item+1)%len(OBJECTS)
        pages=[(optical(text,file=True),target),
               (optical(r["hero"]+" found the "+OBJECTS[peer]+".",file=True),line(r,peer))]
    result=[]
    for label,msg in enumerate(MESSAGES):
        raw=optical(msg)
        for pause,start in enumerate((state,updated)):
            owner,pending=w.net.scan(raw,start,False)
            direct=outcome(w,owner,pending,rng,target)
            views=[]
            for page,goal in pages:
                route,seen=w.net.scan(page,pending,True)
                views.append(outcome(w,route,seen,rng,goal))
            if msg==r["check"]:
                if not pause:
                    assert direct==before["direct"]
                else:
                    assert direct["route"]==source["interrupted"]
                    assert source["view"]==(views[0] if permitted else None)
            result.append(dict(label=label,pause=pause,repeat=int(msg==r["check"]),
                 direct=slim(direct),views=[slim(z) for z in views]))
    assert bits(state)==opening["state"] and proof(rng)==opening["random"]
    return dict(aside=policy(aside),opening=sig(opening),item=item,eligible=permitted,rows=result)


@torch.no_grad()
def run(h,a,i):
    options=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    save(p/"settings.json",options)
    base=fitted(h,a,i)/"exam"/"additional"
    sets,atlas=group(h,a,i)
    net=sets["rms"]
    _,_,data,seal=course(h)
    assert seal==LOCK and len(data)==TRIALS
    receipts=[]
    stamp=sig(options)
    for j,r in enumerate(data):
        name="case%02d.json"%j
        origin=base/name
        assert digest(origin)==read(base/"result.json")["reports"][j]
        path=p/name
        if not path.exists():
            now=time.monotonic()
            root=read(origin)
            live,meta=prepare(net,atlas,r,i,j+TRIALS)
            assert root["opening"]==meta and root["source"]==sig(r)
            trials=[contrasts(net["linked"],atlas,r,u,v) for u,v in
                  zip(live,root["variants"]["rms"],strict=True)]
            save(path,dict(stamp=stamp,index=j,prior=digest(origin),readings=trials,
                 seconds=time.monotonic()-now))
        z=read(path)
        assert (z["stamp"],z["index"],z["prior"])==(stamp,j,digest(origin))
        receipts.append(digest(path))
        print(a,i,j+1,flush=True)
    save(p/"result.json",dict(stamp=stamp,receipts=receipts))


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("h",type=Path)
    q.add_argument("a",choices=MODELS)
    q.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(q.parse_args()))
