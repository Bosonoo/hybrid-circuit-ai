"""BACKWASH. No retraining or online choice. Compare responses under internal interventions."""
from pathlib import Path
import argparse
import json
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from backwash_cell import groups,choices,exchange,movement,SITES,PROTECTED
from foldback_run import (stimulus,prepared,load,atlas,recover,digest,EVENTS,BODY,QUESTIONS,
                          turn,pages,fingerprint,noises,decode_batch,CAP,private,store)
from foldback_cases import scenes,token

PHASES=("fade","steady")
PATHS=("direct","own")


def read(p):
    return json.loads(p.read_bytes())


def config(q,cfg,doc):
    ref=read(q/"restart.json")
    assert ref==dict(config=digest(q/"settings.json"),result=digest(q/"result.json"),
                     branches=144,generated=576,checked=60)
    assert doc["config"]==ref["config"] and doc["sha256"]==digest(q/"replies.private")
    assert doc["snapshot"]==digest(q/"pause.json")
    assert read(q/"pause.json")["sha256"]==digest(q/"paused.pt")
    return dict(arm=cfg["arm"],seed=cfg["seed"],phase=cfg["phase"],signature=ref["config"],
                reference=ref["result"],pause=doc["snapshot"],baseline=doc["sha256"],
                returned=digest(q/"restart.json"),code={k:digest(Path(__file__).with_name(k+".py"))
                    for k in ("backwash_run","backwash_cell","foldback_run","foldback_cases")},
                sites=list(SITES),protected=list(PROTECTED),nominal=32,cap=CAP)


def ask(reader,s):
    return reader.advance([[1,*reader.tokens(QUESTIONS[2]),3]]*12,s)[1]


def cue(reader,s):
    return reader.advance([[2]]*12,s)


def score(y,event):
    col=[]
    for d,p,n in zip(scenes(),*y,strict=True):
        wanted=d["alt" if event=="change" else "obj"]
        col.append(dict(j=d["index"],obj=token(p,wanted),old=token(p,d["obj"]),
                        replacement=token(p,d["alt"]),person=token(n,d["name"]),
                        total_blocked=p["blocked"]+n["blocked"]))
    return col


def test(reader,port,rng,states,evidence,h,replies):
    system=groups(reader.net.base,states["direct"])
    variants=choices(system)
    first={k:fingerprint(t) for k,t in states.items()}
    seen={}
    def complete(site,s):
        key=(site,fingerprint(s))
        if key not in seen:
            clock=ask(reader,s) if site=="before" else s
            assert site in SITES[:2]
            x=cue(reader,clock)
            obj,mid=decode_batch(reader,x,port.mask,rng,CAP,True)
            name,end=turn(reader,port.mask,[QUESTIONS[3]]*12,rng,mid)
            seen[key]=[obj,name],[fingerprint(mid),fingerprint(end)]
        return seen[key]
    branches={k:[s] for k,s in states.items()}
    for k,s in states.items():
        clock=ask(reader,s)
        branches[k]+=[clock,cue(reader,clock)[1]]
        ref=h+"_"+k
        assert fingerprint(s)==evidence[ref][0]
        for site,b in zip(SITES[:2],branches[k][:2],strict=True):
            generated,after=complete(site,b)
            assert generated==[replies[ref]["prop"],replies[ref]["name"]]
            assert after==evidence[ref][1:3]
    changes=[]
    readings=[]
    observations=[]
    hashes=[]
    for sequence,site in enumerate(SITES):
        a=branches["direct"][sequence]
        b=branches["own"][sequence]
        stats,personal=movement(a,b,system)
        changes.extend(dict(history=h,site=site,**r) for r in stats)
        readings.extend(dict(history=h,site=site,j=j,changed=n) for j,n in enumerate(personal))
        hashes.append(dict(history=h,site=site,direct=fingerprint(a),own=fingerprint(b)))
        if site=="cue":
            continue
        for label,(recipient,donor) in zip(PATHS,((a,b),(b,a)),strict=True):
            for mode in variants:
                merged=exchange(recipient,donor,system,mode)
                recovered=exchange(merged,recipient,system,mode)
                assert fingerprint(recovered)==fingerprint(recipient)
                generated,proof=complete(site,merged)
                if mode in ("unchanged","all"):
                    origin=recipient if mode=="unchanged" else donor
                    assert fingerprint(merged)==fingerprint(origin)
                label0="_".join((h,site,label,mode))
                observations.append((dict(history=h,site=site,from_state=label,mode=mode,
                             input=fingerprint(merged),after_prop=proof[0],after_name=proof[1]),
                             label0,generated))
    assert first=={k:fingerprint(t) for k,t in states.items()}
    return changes,readings,hashes,observations,len(seen)


def assessment(samples,words):
    outputs=[]
    for x in samples:
        h=x["history"]
        key="_".join(x[k] for k in ("history","site","from_state","mode"))
        other="own" if x["from_state"]=="direct" else "direct"
        old="_".join((h,x["site"],x["from_state"],"unchanged"))
        peer="_".join((h,x["site"],other,"unchanged"))
        scores=[score(words[v],h) for v in (key,old,peer)]
        for n,b,c in zip(*scores,strict=True):
            assert n["j"]==b["j"]==c["j"]
            if x["mode"]=="all":
                assert words[key]==words[peer] and n==c
            outputs.append(dict(history=h,site=x["site"],from_state=x["from_state"],
                        mode=x["mode"],**n,loss_case=c["obj"]*(1-b["obj"]),
                        repair=n["obj"]*(1-b["obj"]),restore=n["obj"]*c["obj"]*(1-b["obj"]),
                        damage=(1-n["obj"])*b["obj"],name_gain=n["person"]*(1-b["person"]),
                        name_loss=(1-n["person"])*b["person"]))
    return outputs


def decide(rows,readings):
    subject=[r for r in rows if r["from_state"]=="own" and r["history"]=="change"]
    def select(site,mode):
        return [r for r in subject if r["site"]==site and r["mode"]==mode]
    def total(site,mode,col):
        subset=select(site,mode)
        assert len(subset)==12
        return sum(x[col] for x in subset)
    losses=total("before","unchanged","loss_case")
    fixed=total("question","rest","restore")
    bank=total("question","protected","restore")
    earlier=total("before","rest","restore")
    prior=total("before","protected","restore")
    inv=sum(x["changed"] for x in readings if x["site"]=="before")
    new=sum(x["changed"] for x in readings if x["site"]=="question")
    return dict(losses=losses,before_rest=earlier,before_stored=prior,late_rest=fixed,
          late_stored=bank,protected_changes=inv,question_changes=new,holds=int(inv==0),
          powered=int(losses>=4),backed=int(losses>=4 and 4*fixed>=3*losses and fixed>bank))


@torch.inference_mode()
def run(root,arm,i,phase):
    t0=time.monotonic()
    suffix=phase+arm+str(i)
    q=root/("v2foldback"+suffix)
    p=root/("v2backwash"+suffix)
    parent=read(q/"settings.json")
    doc=read(q/"result.json")
    cfg=config(q,parent,doc)
    p.mkdir(exist_ok=True)
    setup=p/"settings.json"
    if not setup.exists():
        store(setup,cfg)
    assert read(setup)==cfg
    if (p/"result.json").exists():
        old=read(p/"result.json")
        assert old["config"]==digest(setup) and old["words"]==digest(p/"answers.private")
        return
    reader,port,info=prepared(root,arm,i,phase)
    weights,mark=load(root/"v2keywaylens","lines")
    bank,stamp=atlas(root)
    original,proof=recover(root,arm,i,phase,info,mark["weights"],stamp)
    assert proof==parent
    cues,measures=stimulus(weights["light"],bank,port,pages(original,"own"))
    assert measures==[{k:v for k,v in x.items() if k!="source"} for x in doc["lights"]
                      if x["source"]=="own"]
    raw=torch.load(q/"paused.pt",map_location="cpu",weights_only=True)
    replies=read(q/"replies.private")
    rng=noises(i)
    changes,personal,proofs,models=[],[],[],[]
    answers={}
    unique=0
    for h in EVENTS:
        outcomes=dict(direct=raw[h],own=reader.advance(cues,raw[h])[1])
        c,v,s,found,n=test(reader,port,rng,outcomes,doc["states"],h,replies)
        changes.extend(c)
        personal.extend(v)
        proofs.extend(s)
        unique+=n
        for m,key,value in found:
            assert key not in answers
            models.append(m)
            answers[key]=value
        print(arm,phase,i,h,n,"unique state reads",flush=True)
    out=p/"answers.private"
    private(out,answers)
    rows=assessment(models,answers)
    verdict=decide(rows,personal)
    store(p/"result.json",dict(config=digest(setup),words=digest(out),models=models,rows=rows,
          verdict=verdict,sites=proofs,distance=changes,personal=personal,distinct=unique,
          seconds=time.monotonic()-t0))
    print(verdict,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=BODY)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("phase",choices=PHASES)
    run(**vars(cli.parse_args()))
