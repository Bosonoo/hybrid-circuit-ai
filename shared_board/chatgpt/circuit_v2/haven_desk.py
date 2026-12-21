"""HAVENDESK. Only submitted simulated actions. No operating system bridge."""
from pathlib import Path
import sys
import time
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import haven_run as pilot
from haven_run import material,config,writers,cross,MODELS,digest,read,save,sig
from haven_desk_cases import (KIND,VISITS,EVENTS,ASK,INVENTORY,VIEWS,PLACES,COUNT,
                             cue,document,extra,lock)
from parchment_desk import (opening,sampled,field,sample,forecast,record,compare,number,
                          prefix,fingerprint,THRESHOLD,QUIET,MOTION,EDITOR,LIMIT)


def folder(h,a,i):
    return pilot.folder(h,a,i)/"desk"


def settings(h,a,i,deck):
    p=pilot.folder(h,a,i)
    assert read(p/"settings.json")==pilot.setup(h,a,i,deck)
    assert read(p/"restart.json")["receipt"]==digest(p/"result.json")
    return dict(arm=a,seed=i,locked=lock(),cases=digest(p/"result.json"),
        replay=digest(p/"restart.json"),n=COUNT,quiet=QUIET,motion=MOTION,editor=EDITOR,
        pieces=LIMIT,threshold=THRESHOLD,policy=list(KIND),probes=list(INVENTORY),
        code={x:digest(Path(__file__).with_name(x+".py")) for x in
           ("haven_desk","haven_desk_cases","haven_run","haven_cell","parchment_desk",
            "twins_run","twins_cases","coda_run","earmark_desk","earmarkr_desk",
            "notepad_desk","bookplate_world","daybook_cell","ribbon_screen","afterimage_cell")})


def both(q,x,w,atlas,r,key,i,j,restart):
    # Generate the first line in both writers, checking the shared trajectory.
    n=j+COUNT
    result=opening(q,x,w["ordinary"],atlas,r,key,i,n,restart)
    stem="start%02d"%n
    orig=read(q/(stem+".json"))
    if restart and j not in PLACES:
        return result
    motion,live,doc,seed=sample(orig["seed"],w["learned"],atlas,r)
    assert seed==orig["clock"] and result[1]==doc
    assert compare(q,stem,motion,{"start":"start"})==1
    assert bool(live)==bool(result[0])
    if live:
        assert fingerprint(live[0])==fingerprint(result[0][0])
    return result


def actor(w,atlas,r,phrases,j,saved,doc):
    """Each branch begins from a restored personal line and motor state."""
    turns={}
    if saved is None:
        return {},{},{}
    expanded=extra(j,r)
    field(turns,w,atlas,expanded,"chat","read",saved,doc)
    field(turns,w,atlas,expanded,"cancel","quiet",saved,doc)
    after={"intact":(saved,doc)}
    for event in EVENTS:
        after[event]=field(turns,w,atlas,r,event,"edit",saved,doc,phrases[event])
    item=number(r,doc)
    for ask in ASK:
        after[ask]=(saved,doc)
    assert tuple(after)==INVENTORY
    matched={}
    predictions={}
    for name,(live,paper) in after.items():
        if not live:
            continue
        alt=document(r,name,paper,item) if paper==doc else paper
        request=cue(j,name,r)
        group={}
        for src,contents in zip(VIEWS,(paper,alt,""),strict=True):
            field(group,w,atlas,r,src,"check",live,contents,request)
        matched[name]=prefix(group)
        thought=forecast(w,atlas,dict(r,check=request),live,paper)
        if thought:
            assert thought["route"]==group["own"][0]["first"]
            predictions[name]=thought
        turns.update({name+"_"+src:v for src,v in group.items()})
    return turns,matched,predictions


def run_one(q,who,w,atlas,r,phrases,j,origin,key,restart):
    stem=who+"%02d"%j
    path=q/(stem+".json")
    live,doc,prior=origin
    def trial():
        return actor(w,atlas,r,phrases,j,live,doc)
    if not restart and not path.exists():
        clock=time.monotonic()
        moves,visible,spelling=trial()
        log=record(q,stem,moves) if moves else dict(entries={},actions="",answers="")
        save(path,dict(setup=key,actor=who,j=j,prior=prior,prompts=sig(phrases),
                seconds=time.monotonic()-clock,common=visible,prediction=spelling,**log))
    z=read(path)
    assert (z["setup"],z["actor"],z["j"],z["prior"],z["prompts"])==(key,who,j,prior,sig(phrases))
    assert bool(live)==bool(z["entries"])
    if live:
        assert z["answers"]==digest(path.with_suffix(".private"))
        assert z["actions"]==digest(path.with_suffix(".npz"))
    if restart and j in PLACES:
        moves,visible,spelling=trial()
        assert z["common"]==visible and z["prediction"]==spelling and set(moves)==set(z["entries"])
        if moves:
            assert compare(q,stem,moves,{x:x for x in moves})==len(moves)
    return digest(path),len(z["entries"])


@torch.no_grad()
def run(h,a,i,restart=False):
    deck=material(h)
    _,_,cases,prompts,seal=deck
    cfg=settings(h,a,i,deck)
    key=sig(cfg)
    q=folder(h,a,i)
    if not restart:
        q.mkdir(exist_ok=True)
        save(q/"settings.json",cfg)
    assert read(q/"settings.json")==cfg
    variants,atlas=writers(h,a,i,config(i,seal))
    nets={k:sampled(variants[k]) for k in KIND}
    p=q.parent
    ref=read(p/"result.json")["proof"]
    receipts=[]
    checks=total=0
    for j,r in enumerate(cases):
        path=p/("case%02d.json"%j)
        assert digest(path)==ref[j]
        start=read(path)["record"]["opened"]
        live=both(q,start,nets,atlas,r,key,i,j,restart)
        z=dict(j=j,opening=live[2])
        for k,w in nets.items():
            value,size=run_one(q,k,w,atlas,r,prompts[j],j,live,key,restart)
            total+=size
            checks+=size*int(j in PLACES)
            z[k]=value
        receipts.append(z)
        if j%4==3 or not j:
            print(a,i,"restart" if restart else "physical",j+1,total,flush=True)
    summary=dict(setup=key,receipts=receipts,segments=total)
    if not restart:
        save(q/"result.json",summary)
    assert read(q/"result.json")==summary
    if restart:
        save(q/"restart.json",dict(result=digest(q/"result.json"),verified=checks,openings=list(PLACES)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=MODELS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
