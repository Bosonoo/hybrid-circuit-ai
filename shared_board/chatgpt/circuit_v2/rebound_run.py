"""REBOUND. Compare all autonomous proposals, then score independent diagnostic copies."""
import argparse
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rebound_cases import (COUNT,decks,REPLAY,VERSIONS,PROMPTS,OBJECTS,sig,DEMO)
from rebound_cell import Rebound,context,correct
from rebound_fit import (old,MODELS,digest,read,save,config,folder as lesson,restore,body,
                         decide,bits,opening,visible,scene)
from rebound_measure import METHODS,measure,summaries,VIEWS
from foldback_run import private


def folder(h,a,i):
    return h/("v2rebound"+a+str(i))


def settings(h,a,i,data):
    trained=lesson(h,a,i)
    origin=old.folder(h,a,i)
    cfg=config(h,a,i,data)
    assert read(trained/"settings.json")==cfg
    assert read(trained/"restart.json")==dict(receipt=digest(trained/"result.json"),repeated=list(DEMO))
    assert read(origin/"settings.json")==old.setup(h,a,i,data[3])
    assert read(origin/"restart.json")["receipt"]==digest(origin/"result.json")
    return dict(arm=a,seed=i,training=sig(cfg),weights=digest(trained/"result.json"),
                earlier=digest(origin/"result.json"),proof=digest(origin/"restart.json"),
                first=COUNT,total=2*COUNT,events=list(PROMPTS),options=list(METHODS),draws=list(REPLAY),
                code={x:digest(Path(__file__).with_name(x+".py")) for x in
                 ("rebound_run","rebound_cases","rebound_measure","rebound_cell","rebound_fit",
                  "haven_run","ownvoice_run","parchment_paths","foldback_run")})


def create(h,a,i,data):
    variants,atlas=body(h,a,i,data)
    base=variants["learned"]
    nets={}
    setup=config(h,a,i,data)
    for k in VERSIONS:
        delta=restore(h,a,i,k,setup)
        nets[k]=Rebound(base.net,delta).requires_grad_(False).eval()
    return base,variants["ordinary"],atlas,nets


def trial(w,normal,atlas,nets,i,j,r,phrases,previous):
    start,manuscript,h,_,rng=opening(w,atlas,r,i,COUNT+j,"fresh")
    if previous:
        assert start==previous["opened"]
    def eye(plain,part="check",page=False):
        return visible(w.desk,atlas,scene(r,part),plain,page)
    query=eye(r["check"])
    images={}
    if start["accepted"]:
        peer=OBJECTS[(start["item"]+1)%4]
        alt=r["hero"]+" found the "+peer+"."
        images={key:eye(line,page=True) for key,line in zip(VIEWS,(manuscript,alt,""),strict=True)}
    events={}
    text={"opening":manuscript}
    cache={}
    for e in PROMPTS:
        if e=="intact":
            middle=h
            action=2
            hold=-1
        else:
            raw=eye(phrases[e],"edit")
            menu,middle,policy=w.net.pulse(raw,h,False)
            action=decide(menu.tolist())
            hold=policy["hold"]
        ref=previous["events"][e]["plans"]["learned"] if previous and e!="intact" else None
        if ref:
            assert ref["state"]==bits(middle) and ref["hold"]==hold
            assert previous["events"][e]["action"]==action
        levels,active=normal.net.scan(query,middle,False)
        before,words=old.emit(w,levels,active,rng)
        if ref:
            assert before==ref["reply"]
        chosen,next_state=w.net.scan(query,middle,False)
        assert torch.equal(chosen,levels)
        if before["route"]!=2:
            assert old.same(next_state,active)
        if j in REPLAY:
            for net in nets.values():
                z,x=net.scan(query,middle,False)
                assert torch.equal(chosen,z) and old.same(next_state,x)
        text[e+"_direct"]=words
        seen={}
        if action==2:
            for v,light in images.items():
                code=(before["state"],v)
                if code not in cache:
                    raw,response=w.net.scan(light,active,True)
                    cue=context(w.net.change,active,response)[0]
                    views={}
                    passages={}
                    for k in METHODS:
                        now=response if k=="baseline" else correct(nets[k].delta,cue,response)
                        if k!="baseline":
                            assert old.same(now[:-1],response[:-1])
                            assert all(torch.equal(t,u) for idx,(t,u) in enumerate(
                                 zip(now[-1],response[-1],strict=True)) if idx!=1)
                            if j in REPLAY:
                                m,b=nets[k].scan(light,active,True)
                                assert torch.equal(m,raw) and old.same(now,b)
                        if v=="blank":
                            answer=dict(menu=raw.tolist(),route=decide(raw.tolist()),state=bits(now))
                        else:
                            answer,passages[k]=old.emit(w,raw,now,rng)
                        views[k]=answer
                    cache[code]=(active,views,passages)
                frozen,view,content=cache[code]
                assert old.same(frozen,active)
                if ref:
                    assert ref["views"][v]==view["baseline"]
                seen[v]=view
                text[e+"_"+v]=content
        events[e]=dict(prompt=sig(phrases.get(e,"")),earlier=action,hold=hold,forecast=before,pages=seen)
        assert before["state"]==bits(active)
    assert start["live"]==bits(h) and old.proof(rng)==start["position"]
    return dict(start=start,cue=sig(r["check"]),trials=events),text


def confirm(record,tape):
    for event,stem in record["trials"].items():
        assert stem["forecast"]["text"]==sig(tape[event+"_direct"])
        for view,values in stem["pages"].items():
            cut=tape[event+"_"+view]
            if view=="blank":
                assert cut=={}
            else:
                for k,r in values.items():
                    assert sig(cut[k])==r["text"]


@torch.inference_mode()
def run(h,a,i,restart=False):
    data=decks(h)
    setup=settings(h,a,i,data)
    root=folder(h,a,i)
    if not restart:
        root.mkdir(exist_ok=True)
        save(root/"settings.json",setup)
    assert setup==read(root/"settings.json")
    models=create(h,a,i,data)
    prior=old.folder(h,a,i)
    hashes=read(prior/"result.json")["proof"]
    scores=[]
    proofs=[]
    for j,(r,text) in enumerate(zip(data[1],data[2],strict=True)):
        name="case%02d.json"%j
        src=hashes[j] if j<COUNT else ""
        before=None
        if src:
            assert digest(prior/name)==src
            before=read(prior/name)["record"]
        path=root/name
        saved=path.with_suffix(".private")
        if not restart and not path.exists():
            t=time.monotonic()
            result,raw=trial(*models,i,j,r,text,before)
            confirm(result,raw)
            private(saved,raw)
            save(path,dict(config=sig(setup),j=j,case=sig(r),source=src,tape=digest(saved),
                           seconds=time.monotonic()-t,record=result))
        x=read(path)
        assert x["j"]==j and x["case"]==sig(r) and x["source"]==src and x["config"]==sig(setup)
        assert x["tape"]==digest(saved)
        confirm(x["record"],read(saved))
        if restart and j in REPLAY:
            verify,raw=trial(*models,i,j,r,text,before)
            assert x["record"]==verify and raw==read(saved)
        proofs.append(digest(path))
        scores.extend(measure(x["record"],j,r,text))
        if (j+1)%4==0 or not j:
            print(a,i,j+1,round(sum(q["finished"] for q in scores)/len(scores),5),flush=True)
    report=summaries(scores)
    record=dict(setup=sig(setup),proofs=proofs,rows=sig(scores),report=report)
    if not restart:
        save(root/"result.json",record)
    assert record==read(root/"result.json")
    if restart:
        save(root/"restart.json",dict(proof=digest(root/"result.json"),verified=list(REPLAY)))
    print(a,i,report["decisions"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("h",type=Path)
    p.add_argument("a",choices=MODELS)
    p.add_argument("i",type=int,choices=(1,2,3))
    p.add_argument("--restart",action="store_true")
    run(**vars(p.parse_args()))
