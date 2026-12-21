"""EARMARK optical response proposals. No actions or external lookups."""
from pathlib import Path
import argparse
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from earmark_fit import (actors,folder,settings,MODELS,LOCK,digest,read,save,proof,visible,sig,same)
from earmark_cases import TRIALS,VARIANTS,ARMS,deck,draws,ENDS
from ownvoice_run import roll,substitute,first,scene,TEMPERATURE,THRESHOLD,replay
from surprise_run import free
from surprise_cases import grade
from twins_cases import line


def config(h,a,i):
    p=folder(h,a,i)
    cfg=settings(h,a,i)
    assert read(p/"settings.json")==cfg
    return dict(arm=a,seed=i,checkpoint=digest(p/"result.json"),fitting=sig(cfg),
              course=LOCK,temperature=TEMPERATURE,gate=THRESHOLD,arms=list(VARIANTS),
              engine=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py"))
                 for k in ("earmark_run","earmark_cell","earmark_cases","ownvoice_run","notepad_course",
                           "notepad_desk","bookplate_world","surprise_run","surprise_cases","daybook_cell")})


def policy(levels):
    return int(levels.argmax()) if float(levels.max())>=THRESHOLD else 2


def bits(h):
    return sig([[proof(v.contiguous()) for v in part] for part in h])


def outcome(actor,levels,h,rng,want):
    nxt,record,final=roll(actor,replay(h),rng.clone())
    route=policy(levels)
    return dict(route=route,menu=levels.tolist(),text=sig(record["text"]),ended=int(record["stopped"]),
       length=len(record["ids"]),first=record["first"],state=bits(h),future=bits(nxt),random=proof(final),
       exact=int(bool(record["stopped"] and want and record["text"]==want)))


def prepare(variants,atlas,r,i,j):
    base=variants["parent"]
    obs,meta=first(base,atlas,r,r["write"])
    assert obs.first>=0
    raw=visible(base.desk,atlas,scene(r,"write"),r["write"],False)
    blank=obs.page.language
    for k,w in variants.items():
        menu,start=w.net.scan(raw,None,False)
        assert same(start,blank) and torch.equal(menu,obs.light)
    attempts=[]
    for seed in draws(i,j):
        rng=torch.Generator().manual_seed(seed).get_state()
        h,answer,post=roll(base,replay(blank),rng.clone())
        text=answer["text"]
        confirm=free(base,replay(blank),rng.clone())
        assert (text,answer["stopped"],len(answer["ids"]),answer["first"])==confirm
        known=grade(r["hero"],text,answer["stopped"])
        eligible=known["exact"]*int(obs.first==0 and meta["observed"])
        a=dict(**known,write=obs.first,accepted=eligible,random=proof(post),
              first=answer["first"],state=bits(h),strength=proof(h[-1][-1].contiguous()))
        attempts.append((h,post,text,a))
    return attempts,meta


def ask(variants,atlas,r,one,other):
    source=variants["parent"]
    state,rng,text,meta=one
    item=meta["item"]
    peer=other[-1]["item"]
    direct=line(r,item) if item>=0 else None
    instead=line(r,peer) if peer>=0 else None
    def pixels(key,paper=False):
        return visible(source.desk,atlas,scene(r,"edit" if key in ("aside","change") else
            "check" if paper else key),text if paper else r[key],paper)
    next_turn=pixels("check")
    name=pixels("read")
    hold=pixels("quiet")
    change=pixels("change")
    aside=pixels("aside")
    # A substituted signal is an examiner-only diagnostic.
    transported=substitute(state,other[0][-1][-1])
    assert same(substitute(transported,state[-1][-1]),state)
    rows={}
    branches={}
    for k in VARIANTS:
        v=variants[k]
        levels,after=v.net.scan(next_turn,state,False)
        current=outcome(v,levels,after,rng,direct)
        reply=outcome(v,*v.net.scan(name,state,False),rng,r["hero"])
        stop,_=v.net.scan(hold,state,False)
        menu,notice=v.net.scan(change,state,False)
        wait,event=v.net.scan(aside,state,False)
        correction=v.net.scan(next_turn,notice,False)
        displaced=v.net.scan(next_turn,event,False)
        if k!="parent":
            assert levels.tolist()==rows["parent"]["direct"]["menu"]
            assert reply["menu"]==rows["parent"]["chat"]["menu"]
            # The competing trajectories with no accepted response in
            # between are numerically identical. Their replay is shared.
            assert torch.equal(stop,branches["hold"])
            assert torch.equal(menu,branches["change"]) and torch.equal(wait,branches["aside"])
            for left,right in [(correction,branches["fix"]),(displaced,branches["later"])]:
                assert torch.equal(left[0],right[0]) and same(left[1],right[1])
        else:
            branches=dict(hold=stop,change=menu,aside=wait,fix=correction,later=displaced)
        rows[k]=dict(direct=current,chat=reply,cancel=policy(stop),change=policy(menu),aside=policy(wait))
    linked=variants["linked"]
    switched=outcome(linked,*linked.net.scan(next_turn,transported,False),rng,instead)
    assert switched["menu"]==rows["linked"]["direct"]["menu"]
    # Old displays remain in the session. Updated prompt and renderer can
    # never write an answer into the story state on the actor's behalf.
    change_answer=outcome(source,*correction,rng,r["changed"]+ENDS[r["second"]])
    file=None
    if meta["accepted"]:
        raw=pixels("check",True)
        levels,page=source.net.scan(raw,displaced[1],True)
        for k in VARIANTS[1:]:
            verify,copy=variants[k].net.scan(raw,displaced[1],True)
            assert torch.equal(levels,verify) and same(copy,page)
        file=outcome(source,levels,page,rng,direct)
    assert bits(state)==meta["state"] and proof(rng)==meta["random"]
    return dict(first=meta,models=rows,exchanged=switched,corrected=change_answer,
         interrupted=policy(displaced[0]),view=file)


@torch.no_grad()
def run(h,a,i):
    cfg=config(h,a,i)
    variants,atlas,_=actors(h,a,i)
    assert set(variants)==set(VARIANTS)
    _,cases,stamp=deck(h)
    assert sig(stamp)==LOCK and len(cases)==TRIALS
    p=folder(h,a,i)/"answers"
    p.mkdir(exist_ok=True)
    save(p/"settings.json",cfg)
    known=[]
    for j,r in enumerate(cases):
        path=p/("case%02d.json"%j)
        if not path.exists():
            now=time.monotonic()
            entries,meta=prepare(variants,atlas,r,i,j)
            result=[ask(variants,atlas,r,entries[b],entries[1-b]) for b in (0,1)]
            save(path,dict(j=j,stamp=sig(cfg),source=sig(r),opening=meta,
                          samples=result,seconds=time.monotonic()-now))
        data=read(path)
        assert (data["j"],data["stamp"],data["source"])==(j,sig(cfg),sig(r))
        known.append(digest(path))
        if j%2==1:
            print(a,i,j+1,flush=True)
    save(p/"result.json",dict(stamp=sig(cfg),reports=known))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=MODELS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(parser.parse_args()))
