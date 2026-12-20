"""A source-varied fourth stream, with wrong words as loss-only tags.

Use only the already staged LANTERN practice authors. The three earlier
archive streams stay untouched and may contain versions of these chapters.
Measure that reuse after collapsing proper names. No training passages or
title strings are included in the public metadata or evaluation input.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_pack import (load,activate,digest,permitted,target,FORBID,norm,omitted,excluded,rejects,
        publish_bytes,unpack,lock,BATCH,WIDTH,STEPS,TICKS,Tokenizer,CODE,ANSWER,GOLD,EDGE,FACT)
from spindle_lessons import SKILLS,THINGS,further
from refrain_lessons import anchors,chapters,SHELVES,scenes,WEAK,HANDHELD,swap,invented
from orchard_cases import NAMES,reserved,mark

SALT=2881743
NEVER=re.compile(r"\b(?:"+"|".join(NAMES)+r")\b",re.I)
WORD=re.compile(r"\b[A-Z][A-Za-z]*\b")
COURSE="orchard"
ROW=3


def sources():
    return {m:digest(Path(__file__).with_name(m+".py")) for m in (
       "orchard_pack","orchard_cases","spindle_pack","spindle_cases","spindle_lessons",
       "refrain_pack","refrain_lessons","book_lantern","book_storybank","book_shelves")}


def mark_body(text):
    return sha256(norm(WORD.sub("*",text)).encode()).hexdigest()


def population(allow):
    count=Counter()
    eligible=[]
    seen=set()
    for origin,records in (("chapter",chapters(SHELVES)),("scene",scenes())):
        for example in records:
            t=example["text"]
            if WEAK.search(t) or not 1200<=len(t.split())<=2050 or FORBID.search(t) or NEVER.search(t):
                continue
            ns,vs=anchors(t,example)
            items=sorted({w for w in vs if w in HANDHELD and w.isalpha() and w.islower()})
            if not ns or not items or not allow([("assistant",t)]):
                continue
            original=mark_body(t)
            if original in seen:
                continue
            eligible.append((original,t,sorted(ns),items))
            count[origin]+=1
            seen.add(original)
    assert len(eligible)>=260
    print("Source eligibility",dict(count),flush=True)
    return eligible,dict(count)


def frame(rng,n,j,item):
    tool,_,_,_,activity,_=SKILLS[j]
    return rng.choice((
        f"{n}, the {j}, had spent the morning {activity}. By noon, it was time to think about the {item}.",
        f"In those days {n} earned a living as a {j}. The story of the {item} began one afternoon, after a long spell of {activity}.",
        f"The {item} was still on the mind of a {j} named {n}. Even the simple work of {activity} had become difficult.",
        f"When people asked what had happened, {n} always mentioned the {item} first. A {j} notices such things. The touch of {tool}, a change in the light, a moment of doubt.",
        f"A good {j} needs patience. {n} had learnt that much from {activity}. But what had patience to do with the {item}?",
        f"The {j} in this story was called {n}. On a quiet day you could find {n} {activity}. This story is about the {item}.",
        f"For {n}, a {j} used to {activity}, the {item} had come to mean something that was hard to explain.",
        f"Of all the things {n} remembered from those days, the {item} stood out most clearly. It was a curious memory for someone who spent so much time {activity} as a {j}.",
    ))


def request(r,n,j,x):
    return r.choice((
        f"Write a long story involving {n} the {j} and the {x}.",
        f"Tell me a long tale of {n}, a {j}. Make the {x} part of it.",
        f"A long story please, about a {j} called {n} and the {x}.",
        f"Write a long scene with the {x} and a {j} named {n}.",
        f"Could you make up a long story about {n} the {j} and the {x}?",
        f"I'd like a long story starring {n}, a {j} with the {x}.",
        f"Please write a long tale with a {j} called {n}. Include the {x}.",
        f"Here's my idea for a long story. {n} is a {j}. Include the {x}.",
    ))


def example(rng,candidate):
    body,text,names,items=candidate
    a=invented(rng,text)
    x=rng.choice(items)
    job=rng.choice([j for j in SKILLS if j!=x and SKILLS[j][0]!=x])
    b=invented(rng,text+" "+a)
    other=rng.choice([o for o in THINGS if o!=x and o!=job and
                    not re.search(r"\b"+re.escape(o)+r"\b",text,re.I)])
    other_job=rng.choice([t for t in SKILLS if t!=job and t not in (x,other)])
    main=swap(text,rng.choice(names),a)
    story=frame(rng,a,job,x)+"\n\n"+main
    choices={a:b,job:other_job,x:other,other:x}
    assert len(choices)==4
    cases=[(request(rng,a,job,x),story),*further(rng,a,job,x,other)]
    return body,cases,choices


def alternatives(codec,answer,choices):
    """Mark one divergent contact per occurrence. No foil after identical prefixes
    with no aligned token, across token boundaries or for an ambiguous surface.
    """
    raw=codec.encode(answer)
    pattern=r"\b(?:"+"|".join(map(re.escape,choices))+r")\b"
    tags=[0]*len(raw.ids)
    spans=raw.offsets
    ids=raw.ids
    p=0
    for m in re.finditer(pattern,answer):
        while p<len(ids) and spans[p][1]<=m.start():
            p+=1
        stop=p
        while stop<len(ids) and spans[stop][0]<m.end():
            stop+=1
        if stop==p:
            continue
        prefix=answer[spans[p][0]:m.start()]
        suffix=answer[m.end():spans[stop-1][1]]
        if prefix.strip() or suffix.strip():
            continue
        if codec.encode(prefix+m[0]+suffix).ids!=ids[p:stop]:
            continue
        other=codec.encode(prefix+choices[m[0]]+suffix).ids
        for index,(actual,foil) in enumerate(zip(ids[p:stop],other),p):
            if actual!=foil:
                assert not tags[index] and 8<=foil+8<4096
                tags[index]=foil+8
                break
    return tags


def compile_turn(codec,q,a,options):
    token=target(codec,q,a,list(options),len(a.split())<=12)
    tags=alternatives(codec,a,options)
    rival=[0]*(len(token)-len(tags)-1)+tags+[0]
    assert len(token)==len(rival)
    for u,v in zip(token,rival):
        if v:
            assert u&ANSWER and u&GOLD and (u&CODE)!=v
    return token,rival


def array(seed,codec,pool,allowed,previous,avoid):
    count=Counter()
    selected=Counter()
    rng=random.Random(SALT+seed)
    stream=np.zeros(WIDTH,dtype="<u2")
    rival=stream.copy()
    cursor=0
    for pass_number in range(12):
        order=list(range(len(pool)))
        rng.shuffle(order)
        for k in order:
            body,turns,keys=example(rng,pool[k])
            session=[(speaker,t) for pair in turns for speaker,t in zip(("user","assistant"),pair,strict=True)]
            if (any(FORBID.search(t) or NEVER.search(t) for _,t in session)
                  or any(rejects(q,avoid) for q,_ in turns) or not allowed(session)
                  or any(FORBID.search(v) or NEVER.search(v) for v in keys.values())):
                count["rejected"]+=1
                continue
            line=[0]
            weights=[0]
            for q,a in turns:
                signal,bad=compile_turn(codec,q,a,keys)
                line.extend(signal)
                weights.extend(bad)
            if len(line)>4050:
                count["oversize"]+=1
                continue
            n=min(WIDTH-cursor,len(line))
            stream[cursor:cursor+n]=line[:n]
            rival[cursor:cursor+n]=weights[:n]
            selected[body]+=1
            count["overlapping_starts"]+=int(body in previous)
            count["starts"]+=1
            count["complete"]+=int(n==len(line))
            cursor+=n
            if cursor==WIDTH:
                count["passes"]=pass_number+1
                count["distinct"]=len(selected)
                count["most"]=max(selected.values())
                count["old_sources"]=len(previous&set(selected))
                count["rivals"]=int(np.count_nonzero(rival))
                assert count["rivals"]>3000
                return stream,rival,dict(count)
        print("pass",seed,pass_number+1,cursor,flush=True)
    raise ValueError("did not fill row")


def audit_rows(batch,codec,check):
    # Check the full sixteen rows, not only the replacement stream.
    earlier=set()
    for n,v in enumerate(batch):
        for who,t in unpack(v&CODE,codec):
            if NEVER.search(t) or (who==1 and norm(t) in check):
                raise ValueError(("new held item",n))
            if n<3 and who==2 and len(t.split())>1000:
                earlier.add(mark_body(t))
    return earlier


def pack(root,i,codec,pop,types,allowed):
    folder=root/("v2spindledata"+str(i))
    info=json.loads((folder/"settings.json").read_bytes())
    raw=folder/"stream.u16"
    assert digest(raw)==info["sha256"] and info["test"]==lock()
    assert info["alphabet"]==digest(root/"v2books/edition1/alphabet.json")
    assert info["seed"]==i and info["lines"][3]=="craft" and info["overlap"]==0
    batch=np.fromfile(raw,dtype="<u2").reshape(BATCH,WIDTH)
    pieces=info["parts"]
    for j,row in enumerate(batch):
        assert pieces[j]["sha256"]==sha256(row.tobytes()).hexdigest()
    held=set(map(norm,reserved()))
    earlier=audit_rows(batch,codec,held)
    avoid=set(map(norm,excluded()|omitted()))|held
    new,rivals,stats=array(i,codec,pop,allowed,earlier,avoid)
    batch[ROW]=new
    assert not np.any((new&CODE)==7)
    assert not np.any(rivals[((new&ANSWER)==0)|((new&GOLD)==0)])
    assert not np.any((rivals!=0)&(rivals==(new&CODE)))
    calls=0
    for who,t in unpack(new&CODE,codec):
        assert not (FORBID.search(t) or NEVER.search(t))
        if who==1:
            calls+=1
            assert not rejects(t,avoid)
    assert (new==0).sum()==stats["starts"]
    engine=sources()
    old_hash=pieces[ROW]["sha256"]
    new_hash=sha256(new.tobytes()).hexdigest()
    assert old_hash!=new_hash
    seed=SALT+i
    pieces[ROW]=dict(row=ROW,group=COURSE,salt=seed,source=engine["orchard_pack"],
           overlap=0,questions=calls,heads=stats["starts"],sha256=new_hash,counts=stats)
    info["lines"][ROW]=COURSE
    out=root/("v2orcharddata"+str(i))
    out.mkdir(exist_ok=True)
    data=batch.tobytes()
    info.update(previous=info["sha256"],displaced=old_hash,sha256=sha256(data).hexdigest(),
          added=engine,corpus=types,reserve=mark(),excluded_fresh=len(held),extra_names=len(NAMES),
          prior_unique=len(earlier),rival=sha256(rivals.tobytes()).hexdigest(),row=ROW,
          questions=sum(p["questions"] for p in pieces),linked=int(((batch&GOLD)>0).sum()),
          reply=int(((batch&ANSWER)>0).sum()),brief=int(((batch&FACT)>0).sum()),
          starts=int((batch==0).sum()),orchard_seed=seed)
    publish_bytes(out/"stream.u16",data)
    publish_bytes(out/"rival.u16",rivals.tobytes())
    publish_bytes(out/"settings.json",json.dumps(info,sort_keys=True).encode())
    print(i,stats,info["sha256"],info["rival"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",nargs="+",choices=(1,2,3),type=int,default=(1,2,3))
    a=p.parse_args()
    print("Extra exam",mark(),flush=True)
    load()
    activate()
    use=permitted()
    data,info=population(use)
    alphabet=Tokenizer.from_file(str(a.root/"v2books/edition1/alphabet.json"))
    for i in a.seeds:
        pack(a.root,i,alphabet,data,info,use)
