"""SELFNAME. Feed only the actor's own output to a simulated file before asking again."""
from pathlib import Path
from hashlib import sha256
import argparse
import time
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from selfname_cases import (N,DRAWS,SOURCES,PANELS,EVENTS,SEED,LENGTH,LIMIT,REPEATS,QUESTION,
                             INTERRUPTION,freeze,scenes,signature,score,summary)
from turnback_page import Ask,fits,fit
from inset_cell import Pins
import insetr_fit as eye
from insetr_fit import prepared,read,digest,save,restore,BODIES
from foldback_run import observation,load,atlas,private,fingerprint,decode_batch,TEMP
from foldback_cases import excerpt
from book_train import count

LOCK="cdf6f406fb24f4e0edad87e4a8648b1566faffae922932900eb08df0d64a02c7"


def folder(h,a,i):
    return h/("v2selfname"+a+str(i))


def method(h,a,i):
    assert freeze()==LOCK and TEMP==.8
    p=eye.folder(h,a,i)
    source=read(p/"settings.json")
    receipt=read(p/"result.json")
    assert receipt["version"]==eye.signature(source)
    assert receipt["records"]["mixed"]==digest(p/"mixed.json")
    original=read(p/"mixed.json")
    assert original["training"]==digest(p/"mixed"/"real.json")
    assert original["settings"]==receipt["version"]
    assert source["arm"]==a and source["seed"]==i
    parent=h/("v2longviewfitfade"+a+str(i))
    control=fit.folder(h,i)
    assert read(control/"restart.json")["result"]==digest(control/"result.json")
    return dict(arm=a,seed=i,seal=LOCK,temperature=TEMP,counts=dict(LENGTH),
        variants=list(PANELS),exam=list(EVENTS),sources=list(SOURCES),
        samples=list(DRAWS),repeat=[list(x) for x in REPEATS],source=source["parent"],
        reader=digest(p/"mixed.json"),decision=digest(control/"result.json"),
        continuation=digest(parent/"proof.json"),steps=4096,max_contacts=LIMIT,
        framework=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py"))
             for k in ("selfname_cases","selfname_run","turnback_page","polarity_fit","polarity_cell",
                 "inset_cell","inset_body","insetr_fit","longview_load","longview_run","foldback_run",
                 "foldback_cases","book_reply","refrain_run","bookplate_world","bookplate_cell")})


def actor(h,a,i,cfg):
    reader,port,source=prepared(h,a,i,"fade")
    assert source["sha256"]==cfg["source"]
    setup=eye.config(h,a,i,source,eye.seals())
    prior=eye.folder(h,a,i)
    assert setup==read(prior/"settings.json")
    older=read(eye.parent.folder(h,a,i)/"settings.json")
    assert read(prior/"mixed"/"settings.json")==eye.setup(setup,older,"mixed")
    pins=Pins(reader.net.embedding.weight,port)
    extension=restore(h,a,i,"mixed")
    learner=fit.restore(h,i,"ordered",fits(h,i))
    writer=Ask(reader,port,pins,extension,learner)
    lens,form=load(h/"v2keywaylens","lines")
    bank,stamp=atlas(h)
    audit=dict(model=source["checkpoint"],page=count(extension),body=source["count"],
         decision=count(learner),light=form["weights"],layout=stamp)
    return writer,lens["light"],bank,audit


def rng(i,panel,d):
    key=SEED+1009*i+103*PANELS.index(panel)+13*d
    return torch.rand(64,N,generator=torch.Generator().manual_seed(key),dtype=torch.float64)


def generate(w,lines,s,noise,maximum,greedy):
    assert len(lines)==N
    before=None if s is None else fingerprint(s)
    start=w.reader.advance([([0] if s is None else [])+[1,*w.reader.tokens(x),3,2] for x in lines],s)
    answers,after=decode_batch(w.reader,start,w.port.mask,noise,maximum,greedy)
    assert s is None or fingerprint(s)==before
    return answers,after


def begin(w,panel,i,d):
    scene=scenes(panel)
    noise=rng(i,panel,d)
    start,s=generate(w,[r["request"] for r in scene],None,noise,LENGTH[panel],False)
    # No artificial boundary after a missing stop. That opening still fails.
    aside,t=generate(w,[INTERRUPTION]*N,s,noise,LIMIT,True)
    change,u=generate(w,[r["change"] for r in scene],s,noise,LIMIT,True)
    states=dict(latest=s,aside=t,change=u)
    return dict(opening=start,aside=aside,change=change),states


def display(lens,tiles,drafts):
    images=[]
    receipt=[]
    for j,reply in enumerate(drafts):
        paper=excerpt(reply["text"],"own",j)
        y=observation(lens,tiles,j,paper)
        ok=y is not None
        if not ok:
            y=np.empty(0,dtype=np.int16)
        receipt.append(dict(j=j,shown=signature(paper),valid=int(ok),
                    observed=sha256(y.tobytes()).hexdigest(),
                    exact=int(ok and y.tolist()==[ord(c)-32 for c in paper]),size=len(y)))
        images.append(y)
    assert len(images)==N
    return images,receipt


def answer(w,s,event,source,light,noise):
    cap=64 if event=="line" else LIMIT
    start=fingerprint(s)
    query=[QUESTION[event]]*N
    if source=="direct":
        words,t=generate(w,query,s,noise,cap,True)
        evidence=dict(read=0,active=0,current=0.,first="",change=0.,n=N)
    else:
        used=[]
        def open_paper():
            used.append(1)
            return light()
        words,tail,evidence=w.speak(w.start(s),query,open_paper,noise,cap)
        assert len(used)==evidence["read"]<=1
        t=tail[:-1]
    assert fingerprint(s)==start
    return words,dict(start=start,tail=fingerprint(t),words=signature(words),**evidence)


def investigate(w,s,event,worlds,noise):
    # Explicitly score every view if reading. For a declined inspection the
    # same answer must match the unloaded writer and leave the same body.
    replies={}
    trace={}
    for src in SOURCES:
        if src in ("other","blank") and not trace["own"]["read"]:
            replies[src],trace[src]=replies["own"],trace["own"]
            continue
        a,b=answer(w,s,event,src,lambda:worlds[src],noise)
        replies[src],trace[src]=a,b
    same={(v["current"],v["read"],v["first"]) for k,v in trace.items() if k!="direct"}
    assert len(same)==1
    visit=int(trace["own"]["read"])
    if not visit:
        assert replies["own"]==replies["direct"]
        assert trace["own"]["tail"]==trace["direct"]["tail"]
    return replies,dict(read=visit,details=trace)

def stage(k):
    return {"revision":"change","delayed":"aside"}.get(k,"latest")


def screen(audit,vision,states):
    return dict(tensors={k:fingerprint(s) for k,s in states.items()},light=vision,
                book=signature(audit))


def analyse(payload,tape):
    assert set(tape)=={"0","1"}
    assert set(payload["wires"])==set(tape)
    for k in tape:
        row=tape[k]
        assert set(row)=={"opening","aside","change",*EVENTS}
        assert all(len(row[b])==N for b in ("opening","aside","change"))
        info=payload["starts"][k]
        assert info["book"]==signature({s:row[s] for s in ("opening","aside","change")})
        assert all(q["shown"]==signature(excerpt(row["opening"][j]["text"],"own",j))
                   for j,q in enumerate(info["light"]))
        for event in EVENTS:
            data=payload["wires"][k][event]
            wired=data["details"]
            assert set(row[event])==set(wired)==set(SOURCES)
            assert len({wired[v]["current"] for v in SOURCES[1:]})==1
            for v in SOURCES:
                w=wired[v]
                assert w["read"]==int(v!="direct")*data["read"]
                assert w["start"]==info["tensors"][stage(event)]
                assert w["words"]==signature(row[event][v]) and len(row[event][v])==N
                assert 0<=w["active"]<=N*w["read"]
                assert all(z["reason"] in ("end","limit") for z in row[event][v])
                if not w["read"]:
                    assert row[event][v]==row[event]["direct"]
                    assert w["tail"]==wired["direct"]["tail"]
    assert all(payload["wires"][k][event]["details"]["own"]["current"]==
               payload["wires"]["0"][event]["details"]["own"]["current"]
               for k in tape for event in EVENTS)
    for k in tape:
        assert payload["wires"][k]["choice"]["details"]["own"]["current"]==(
               payload["wires"][k]["delayed"]["details"]["own"]["current"])
    rows=score(payload["panel"],tape,payload["wires"])
    results=summary(rows)
    return rows,results


def run_panel(p,cfg,k,actor_info,restart):
    w,lens,tiles,info=actor_info
    path=p/(k+".json")
    tape=path.with_suffix(".private")
    i=cfg["seed"]
    if restart or not path.exists():
        start=time.monotonic()
        records={}
        states={}
        views={}
        starts={}
        for d in DRAWS:
            name=str(d)
            story,latest=begin(w,k,i,d)
            display_rows,vis=display(lens,tiles,story["opening"])
            starts[name]=screen(story,vis,latest)
            records[name],states[name],views[name]=story,latest,display_rows
            print("open",k,d,sum(y["exact"] for y in vis),flush=True)
        empty,blank=display(lens,tiles,[dict(text="") for _ in range(N)])
        checks={}
        meta=dict(setup=signature(cfg),starts=starts,blank=blank,panel=k,model=info)
        if restart:
            prior=read(path)
            assert all(meta[u]==prior[u] for u in meta)
            assert digest(tape)==prior["text"]
            actual=read(tape)
        for d in DRAWS:
            name=str(d)
            checks[name]={}
            live=states[name]
            lights=dict(own=views[name],other=views[str(1-d)],blank=empty)
            if restart:
                assert all(actual[name][r]==records[name][r] for r in records[name])
                for panel,seq,e,view in REPEATS:
                    if panel!=k or seq!=d:
                        continue
                    result,confirm=answer(w,live[stage(e)],e,view,lambda:lights[view],rng(i,k,d))
                    assert actual[name][e][view]==result
                    assert prior["wires"][name][e]["details"][view]==confirm
            else:
                for e in EVENTS:
                    result,m=investigate(w,live[stage(e)],e,lights,rng(i,k,d))
                    records[name][e]=result
                    checks[name][e]=m
                    print(k,d,e,m["read"],flush=True)
            assert starts[name]["tensors"]=={s:fingerprint(t) for s,t in live.items()}
        if not restart:
            meta["wires"]=checks
            rows,out=analyse(meta,records)
            private(tape,records)
            save(path,dict(**meta,text=digest(tape),records=signature(rows),out=out,
                            seconds=time.monotonic()-start))
    report=read(path)
    assert report["model"]==info and report["setup"]==signature(cfg) and report["text"]==digest(tape)
    rows,out=analyse(report,read(tape))
    assert report["records"]==signature(rows) and report["out"]==out
    print(k,out["verdict"],flush=True)
    return digest(path)


@torch.inference_mode()
def run(h,a,i,restart=False):
    cfg=method(h,a,i)
    p=folder(h,a,i)
    if not restart:
        p.mkdir(exist_ok=True)
        save(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    w=actor(h,a,i,cfg)
    tag={k:run_panel(p,cfg,k,w,restart) for k in PANELS}
    receipt=dict(settings=digest(p/"settings.json"),reports=tag)
    if not restart:
        save(p/"result.json",receipt)
    assert read(p/"result.json")==receipt
    if restart:
        save(p/"restart.json",dict(receipt=digest(p/"result.json"),replayed=cfg["repeat"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=BODIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
