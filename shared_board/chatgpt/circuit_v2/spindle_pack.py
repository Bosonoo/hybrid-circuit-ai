"""Pack 16 continuous teaching streams. No answer metadata enters the circuit."""
from collections import Counter
from pathlib import Path
from random import Random
from hashlib import sha256
import argparse
import json
import re
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
from refrain_pack import (target,publish_bytes,digest,read,permitted,load,activate,
                          CODE,ANSWER,GOLD,FACT,EDGE,excluded)
from refrain_cases import PEOPLE
from abacus_cases import CAST as EXTRA
from spindle_lessons import working,discussion,arithmetic,role,passages,mixed,short,jobs,reconsider
from spindle_fiction import craft
from spindle_cases import HELD_NAMES,problems,omitted,lock

SEED=271631
STEPS,BATCH,TICKS=10240,16,256
WIDTH=STEPS*TICKS+1
REPLAY=("discussion","library","changes","castclean")
LINES=("archive",)*3+("craft","work","short","revise","chat","number","number",
        "handovers","diverse")+REPLAY
NAMES=sorted(set(HELD_NAMES)|set(EXTRA)|{k[0] for k in PEOPLE})
FORBID=re.compile(r"\b(?:"+"|".join(re.escape(k) for k in NAMES)+r")\b",re.I)
NUM=re.compile(r"(?<!\d)\d{1,2}(?!\d)")
HELD_PAIRS={tuple(sorted((q["a"],q["b"]))) for q in problems() if q["task"] in ("total","near","far")}


def restricted(question):
    hits=[int(n) for n in NUM.findall(question)]
    return any(tuple(sorted((a,b))) in HELD_PAIRS for j,a in enumerate(hits) for b in hits[j+1:])


def norm(s):
    return " ".join(s.lower().split())


def rejects(q,avoid):
    return norm(q) in avoid or restricted(q)


def unpack(x,codec):
    """Yield role, text for each complete or final truncated turn."""
    fields=np.flatnonzero(x<8)
    for j,start in enumerate(fields):
        if x[start] in (1,2):
            stop=fields[j+1] if j+1<len(fields) else len(x)
            yield int(x[start]),codec.decode((x[start+1:stop].astype(np.int32)-8).tolist())


def valid_replay(seq,codec,avoid):
    for role_id,text in unpack(seq&CODE,codec):
        if FORBID.search(text) or (role_id==1 and rejects(text,avoid)):
            return False
    return True


def repeat(folder,tag,rng,code,codec,avoid):
    a,sha=read(folder,tag+"_000",code)
    starts=np.flatnonzero(a==0)
    begin=int(rng.choice(starts[(starts>=65537)&(starts<len(a)-WIDTH-32768)]))
    j=int(np.searchsorted(starts,begin))
    n=dropped=0
    built=[]
    while n<WIDTH:
        if j>=len(starts)-1:
            j=int(np.searchsorted(starts,65537))
        v=a[starts[j]:starts[j+1]]
        j+=1
        if not valid_replay(v,codec,avoid):
            dropped+=1
            continue
        n+=len(v)
        built.append(v)
    return np.concatenate(built)[:WIDTH],dict(part=tag+"_000",original=sha,start=begin,skipped=dropped)


def lesson(r,group,stories):
    if group=="archive":
        return next(stories)
    if group=="craft":
        return craft(r)
    if group=="work":
        return working(r)
    if group=="short":
        return r.choice((working,working,short))(r)
    if group=="revise":
        return r.choice((reconsider,working,discussion))(r)
    if group=="chat":
        return r.choice((discussion,discussion,mixed))(r)
    if group=="number":
        return arithmetic(r)
    if group=="handovers":
        return role(r)
    if group=="diverse":
        return r.choice((mixed,mixed,mixed,jobs))(r)
    raise ValueError(group)


def build(group,r,codec,allow,avoid,stories):
    cursor=0
    row=np.empty(WIDTH,dtype="<u2")
    counts=Counter()
    consecutive=0
    while cursor<WIDTH:
        kind,turns,keys=lesson(r,group,stories)
        session=[(speaker,t) for pair in turns for speaker,t in zip(("user","assistant"),pair,strict=True)]
        consecutive+=1
        if consecutive>3000:
            raise ValueError(("no valid teaching examples",group))
        if (any(FORBID.search(t) for _,t in session) or any(rejects(q,avoid) for q,_ in turns)
            or not allow(session)):
            counts["excluded"]+=1
            continue
        case=[0]
        for q,a in turns:
            case.extend(target(codec,q,a,keys,len(a.split())<=12))
        if group in ("archive","craft") and len(case)>4050:
            counts["oversize"]+=1
            continue
        n=min(WIDTH-cursor,len(case))
        row[cursor:cursor+n]=case[:n]
        cursor+=n
        counts["example_"+kind]+=1
        consecutive=0
    return row,dict(counts=dict(counts))


def sources():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("spindle_pack","spindle_cases","spindle_lessons","spindle_fiction","refrain_pack",
             "refrain_lessons","book_lantern","book_salon","book_rivals","book_shelves",
             "book_storybank","book_mix","book_chapters","galley_lessons","abacus_cases")}


def create(root,i):
    assert i in (1,2,3) and len(LINES)==BATCH
    load()
    activate()
    h=root/"v2books"/"edition1"
    file=h/"alphabet.json"
    codec=Tokenizer.from_file(str(file))
    alphabet=digest(file)
    allow=permitted()
    avoid=set(map(norm,excluded()|omitted()))
    out=root/("v2spindledata"+str(i))
    out.mkdir(exist_ok=True)
    source=sources()
    signature=sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
    cache=out/("build"+signature[:12])
    cache.mkdir(exist_ok=True)
    pieces=[]
    batch=np.empty((BATCH,WIDTH),dtype="<u2")
    for j,g in enumerate(LINES):
        salt=SEED+103*i+j
        rng=Random(salt)
        settings=cache/(str(j)+".info")
        local=cache/(str(j)+".u16")
        if settings.exists():
            meta=json.loads(settings.read_bytes())
            assert meta["sha256"]==digest(local) and (meta["salt"],meta["source"])==(salt,signature)
            row=np.fromfile(local,dtype="<u2")
        else:
            if g in REPLAY:
                row,meta=repeat(h,g,rng,alphabet,codec,avoid)
            else:
                row,meta=build(g,rng,codec,allow,avoid,passages(rng))
            assert row.shape==(WIDTH,) and row[0]==0 and not np.any((row&CODE)==7)
            assert not np.any(((row&ANSWER)==0)&((row&(GOLD|FACT|EDGE))!=0))
            calls=0
            guarded=0
            for who,s in unpack(row&CODE,codec):
                # Validate every completed user turn after independent decoding.
                if FORBID.search(s):
                    raise ValueError(("name at",j,calls))
                if who==1:
                    calls+=1
                    if rejects(s,avoid):
                        guarded+=1
            assert guarded==0
            meta.update(row=j,group=g,salt=salt,questions=calls,overlap=guarded,source=signature,
                        sha256=sha256(row.tobytes()).hexdigest(),heads=int((row==0).sum()))
            publish_bytes(local,row.tobytes())
            publish_bytes(settings,json.dumps(meta,sort_keys=True).encode())
        batch[j]=row
        pieces.append(meta)
        print(i,j,g,meta["questions"],meta["heads"],flush=True)
    raw=batch.tobytes()
    cfg=dict(source=SEED,seed=i,batch=BATCH,width=WIDTH,steps=STEPS,ticks=TICKS,test=lock(),
           alphabet=alphabet,sha256=sha256(raw).hexdigest(),bytes=len(raw),overlap=sum(r["overlap"] for r in pieces),
           questions=sum(r["questions"] for r in pieces),names=len(NAMES),holds=len(avoid),
           pair_count=len(HELD_PAIRS),skip=sha256(json.dumps(sorted(avoid)).encode()).hexdigest(),
           lines=LINES,parts=pieces,linked=int(((batch&GOLD)>0).sum()),reply=int(((batch&ANSWER)>0).sum()),
           brief=int(((batch&FACT)>0).sum()),starts=int((batch==0).sum()),code=source)
    publish_bytes(out/"stream.u16",raw)
    publish_bytes(out/"settings.json",json.dumps(cfg,sort_keys=True).encode())
    print("sealed",i,cfg["sha256"],cfg["questions"],cfg["overlap"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1,2,3])
    a=cli.parse_args()
    for n in a.seeds:
        create(a.root,n)
