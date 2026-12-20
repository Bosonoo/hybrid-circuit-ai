"""Separate words seen alone from the same words preceded by a space.

The only unprompted answers are in the guess fields. Neither reference
contributes to them. Every model and input package is frozen.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import argparse
import json
import re
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,digest
from carry_cases import cases,STEMS,PAUSE,QUESTION,N,LAGS,ENDS,label
from carry_run import ask,batch,change
from waymark_run import open_actor
from waymark_tune import FAMILIES,readpack
from waymark_lessons import OBJECTS,OFFSET,QUERY,ENDING,CODE
from keyway_run import source

SEED=927361
KNOWN="What was my object? One word."
QUEST=(QUESTION,KNOWN)
FITS=tuple(FAMILIES)
BASE=tuple(f for f in FITS if f!="washbase")


def count(codec,w):
    return tuple(len(codec.encode(prefix+w).ids) for prefix in (" ",""))


def pairs(codec):
    rows=cases()
    avoid=set(re.findall("[a-z]+",(" ".join([PAUSE,*QUEST,*[x for x,y,z in STEMS]])).lower()))
    bag=[x for x in OBJECTS if x not in avoid and x[0] not in "aeiou"]
    Random(SEED).shuffle(bag)
    matches=[]
    for i,side,_,w in rows:
        key=count(codec,w)
        search=key if key!=(1,1) else (1,2)
        take=next(x for x in bag if count(codec,x)==search)
        bag.remove(take)
        matches.append((i,side,STEMS[i][0].format(take),take))
    assert len(set(x[-1] for x in matches))==N
    assert sum(count(codec,a[-1])==count(codec,b[-1]) for a,b in zip(rows,matches,strict=True))==22
    return rows,matches


def fingerprint(codec):
    return sha256(json.dumps((pairs(codec),QUEST,label(),SEED)).encode()).hexdigest()


def exposure(root,codec,i):
    full,receipt=readpack(root,i)
    rows=(full[:,:8].numpy().astype(np.int32)&CODE).reshape(-1,full.size(2))
    assert KNOWN in {q+e for q in QUERY for e in ENDING}
    counts=Counter()
    questions=Counter()
    for step in rows:
        left=step[:OFFSET].tolist()
        s=step[OFFSET:].tolist()
        assert s[0]==1 and left[-1]==3
        prompt=tuple(s[1:s.index(3)])
        questions[prompt]+=1
        start=s.index(2)
        obj=tuple(s[start+1:s.index(3,start+1)])
        counts[obj]+=1
        counts[(obj,prompt)]+=1
    enc=lambda w:tuple(k+8 for k in codec.encode(w).ids)
    exposures=[]
    for familiar,points in enumerate(pairs(codec)):
        for j,(_,_,_,word) in enumerate(points):
            n=counts[enc(word)]
            assert bool(n)==bool(familiar)
            widths=count(codec,word)
            exposures.append(dict(known=familiar,index=j,n=n,in_width=widths[0],out_width=widths[1],
                             same_first=enc(word)[0]==enc(" "+word)[0],matched=int(count(codec,cases()[j][-1])==widths),
                             q0=counts[enc(word),enc(QUEST[0])],q1=counts[enc(word),enc(QUEST[1])]))
    q=[questions[enc(w)] for w in QUEST]
    assert q[0]==0 and q[1]>0
    return dict(rows=exposures,questions=q,practice=receipt["sha256"],seed=i,case=fingerprint(codec))


def likelihood(reader,head,state,answers):
    alternatives=[reader.tokens(w)+[3] for w in answers]
    x=batch([alternatives[c] for j in range(N) for c in (j,j^1)])
    assert x.size(1)<=ENDS
    tiled=change(state,lambda u:u.repeat_interleave(2,dim=0))
    z,_=reader.net(x[:,:-1],tiled)
    output=torch.cat((head.repeat_interleave(2,dim=0)[:,None],z),1)
    p=output.double().log_softmax(-1).gather(-1,x[:,:,None])[:,:,0]
    full=(p*(x>0)).sum(1).view(N,2)
    first=p[:,0].reshape(N,2)
    assert torch.isfinite(full).all()
    return torch.stack((first,full),2).tolist()


def measure(reader,items,ref):
    net=reader.net
    noise=reader.tokens(PAUSE*36)[:max(LAGS)]
    cmds=batch([[0,1,*reader.tokens(q),3,2] for i,k,q,w in items],True)
    rows=[]
    done=0
    _,state=net(cmds)
    for lag in LAGS:
        while done<lag:
            m=min(lag-done,64)
            _,state=net(torch.tensor([noise[done:done+m]]*N),state)
            done+=m
        _,saved=net(torch.full((N,1),3),state)
        for j,question in enumerate(QUEST):
            head,post,guess=ask(reader,saved,[[1,*reader.tokens(question),3,2]]*N)
            bare,space=[likelihood(reader,head,post,[pre+w for i,k,q,w in items]) for pre in (""," ")]
            for index,(word,end) in enumerate(guess):
                target=items[index][-1]
                success=bool(end and word.lower().strip().rstrip(".!?")==target)
                free=dict(digest=sha256(word.encode()).hexdigest(),ended=int(end),exact=int(success))
                if ref is not None and not j:
                    row=ref[(lag,index//2)]
                    assert row["answers"][index%2]==free
                    assert all(abs(x[1]-y)<1e-8 for x,y in zip(bare[index],row["logp"][index%2],strict=True))
                rows.append(dict(lag=lag,q=j,index=index,guess=free,leading=int(word.startswith(" ")),
                                 literal=int(word==target and end),bare=bare[index],space=space[index]))
    return rows


@torch.inference_mode()
def run(root,a,i,fit):
    name=a+str(i)
    folder=root/("v2spacebar"+("trained" if fit else "before")+name)
    folder.mkdir(exist_ok=True)
    start=time.monotonic()
    p=folder/"score.json"
    if p.exists():
        assert json.loads(p.read_bytes())["script"]==digest(Path(__file__))
        return
    trial,reader=open_actor(root,a,i,fit)
    fix=root/("v2spacebardata"+str(i))
    fix.mkdir(exist_ok=True)
    file=fix/"counts.json"
    if not file.exists():
        store(file,exposure(root,reader.codec,i))
    ext=json.loads(file.read_bytes())
    assert ext["case"]==fingerprint(reader.codec)
    origin=(root/("v2waymarktrained"+name)/"carry.json" if fit else
            root/("v2carryparent"+name)/"score.json")
    previous=json.loads(origin.read_bytes())
    ref={(r["lag"],r["pair"]):r for r in previous["rows"] if r["mode"]=="live"}
    result=[]
    for known,items in enumerate(pairs(reader.codec)):
        record=measure(reader,items,None if known else ref)
        for choice in range(2):
            print(name,fit,known,choice,[sum(r["guess"]["exact"] for r in record
                if r["lag"]==d and r["q"]==choice) for d in LAGS],flush=True)
        result.extend(dict(known=known,**r) for r in record)
    store(p,dict(model=name,seed=i,after=fit,rows=result,previous=digest(origin),stimuli=digest(file),
                 program={k:source(k) for k in ("carry_cases","carry_run","waymark_run","spacebar_run")},
                 weights=trial.proof["speech"],script=digest(Path(__file__)),seconds=time.monotonic()-start))


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("root",type=Path)
    cmd.add_argument("family",choices=FITS)
    cmd.add_argument("seed",type=int,choices=(1,2,3))
    cmd.add_argument("--trained",action="store_true")
    opt=cmd.parse_args()
    assert opt.trained or opt.family in BASE
    run(opt.root,opt.family,opt.seed,opt.trained)
