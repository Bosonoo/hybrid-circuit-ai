"""Freeze 16 long continuous practice streams and audit the novel requests.

Each row has 5120*256+1 contacts. The low twelve bits are the sole input
to the circuit. The other four are strictly loss-side weights. A request
gets no position, identity or event label. Role-specific queries are mixed
with ordinary text. Reserved schools and their unpublished contents stay
in the local store.
"""
from pathlib import Path
from random import Random
from hashlib import sha256
from collections import Counter
import argparse
import json
import re
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from refrain_cases import PEOPLE,WHAT,WHO,CASES,cases,mark
from refrain_lessons import passages,short,reconsider,mixed,jobs
from book_lantern import load,activate,short as renamed,permitted
from book_stream import digest,read,CODE,ANSWER
from jot_pack import exclusions as desk
from waymark_pack import exclusions as questions
from tokenizers import Tokenizer

STEPS,BATCH,TICKS=5120,16,256
WIDTH=STEPS*TICKS+1
SOURCE=8064402
REPLAY=("discussion","library","changes","castclean")
LINES=("long",)*5+("short","brief","change","jobs","jobs","mixed","mixed")+REPLAY
GOLD=1<<12
EDGE=2<<12
FACT=4<<12
TARGET=GOLD|EDGE|FACT|ANSWER
FORBID=re.compile(r"(?i)\b(?:"+"|".join(re.escape(p[0]) for p in PEOPLE)+r")\b")


def excluded():
    return desk()|questions()|{r[mode] for r in cases() for mode in CASES}|{WHO,WHAT}


def publish_bytes(file,value):
    if file.exists():
        assert sha256(value).hexdigest()==digest(file)
    else:
        with file.open("xb") as f:
            f.write(value)


def target(encoder,prompt,reply,anchors,tiny):
    # Teach reuse without a pointing target. Select complete mentions, using
    # token offsets to cover a name that spans a number of word pieces.
    raw=encoder.encode(reply)
    q=encoder.encode(prompt)
    assert encoder.decode(q.ids)==prompt and encoder.decode(raw.ids)==reply
    out=[1,*[i+8 for i in q.ids],3,2]
    spans=[]
    if anchors:
        spans=[m.span() for m in re.finditer(r"\b(?:"+"|".join(re.escape(a) for a in anchors)+r")\b",reply,re.I)]
    p=0
    brief=FACT if tiny else 0
    for j,(index,(start,end)) in enumerate(zip(raw.ids,raw.offsets,strict=True)):
        while p<len(spans) and start>=spans[p][1]:
            p+=1
        tied=p<len(spans) and end>spans[p][0]
        out.append((index+8)|ANSWER|(GOLD if tied else 0)|(EDGE if j<6 else 0)|brief)
    out.append(3|ANSWER|EDGE|brief)
    return out


def pool(rng):
    a=passages(rng)
    b=renamed(rng)
    def lessons(group):
        if group=="long":
            return next(a)
        if group=="brief":
            _,row=next(b)
            return "brief",[(q,a) for (_,q),(_,a) in zip(row[::2],row[1::2],strict=True)],()
        return dict(short=short,change=reconsider,jobs=jobs,mixed=mixed)[group](rng)
    return lessons


def produce(rng,group,encoder,draw,held,excluded_names,counts,receipts,allowed):
    row=[]
    while len(row)<WIDTH:
        kind,lesson,terms=draw(group)
        session=[(role,s) for pair in lesson for role,s in zip(("user","assistant"),pair,strict=True)]
        if (any(q in held for q,a in lesson) or any(FORBID.search(s) for _,s in session)
            or not allowed(session)):
            counts["excluded"]+=1
            continue
        case=[0]
        for j,(q,a) in enumerate(lesson):
            small=(j>0 and group in ("long","short","brief")) or group in ("jobs","change")
            case.extend(target(encoder,q,a,terms,small))
        numeric=np.asarray(case,dtype="<u2")
        if group=="long" and len(case)>4050:
            counts["oversize"]+=1
            continue
        if any(code in (numeric&CODE).tobytes() for code in excluded_names):
            counts["later_excluded"]+=1
            continue
        counts[kind]+=1
        receipts.update(numeric.tobytes())
        row.extend(case)
    return np.asarray(row[:WIDTH],dtype="<u2")


def repeat(folder,tag,rng,code,block):
    # Use full documents from existing practice partitions. Start after the
    # feeder's diagnostic prefix. Do not reset state at arbitrary chunk ends.
    a,source=read(folder,tag+"_000",code)
    starts=np.flatnonzero(a==0)
    begin=int(rng.choice(starts[(starts>=65537)&(starts<len(a)-WIDTH-32768)]))
    j=int(np.searchsorted(starts,begin))
    row=[]
    n=0
    omitted=0
    while n<WIDTH:
        if j>=len(starts)-1:
            j=int(np.searchsorted(starts,65537))
        z=a[starts[j]:starts[j+1]]
        j+=1
        t=(z&CODE).tobytes()
        if any(k in t for k in block):
            omitted+=1
            continue
        row.append(z)
        n+=len(z)
    seq=np.concatenate(row)[:WIDTH]
    return seq,dict(part=tag+"_000",source=source,start=begin,skipped=omitted)


def create(root,seed):
    load()
    activate()
    held=excluded()
    folder=root/"v2books"/"edition1"
    book=folder/"alphabet.json"
    encoder=Tokenizer.from_file(str(book))
    code=digest(book)
    rng=Random(SOURCE+seed)
    draw=pool(rng)
    def signal(sentence):
        return np.asarray([k+8 for k in encoder.encode(sentence).ids],dtype="<u2").tobytes()
    held_names=sorted(set(signal(prefix+name) for name,*_ in PEOPLE for prefix in (""," ")))
    block=held_names+[signal(s) for s in sorted(held)]
    counts=Counter()
    receipts=sha256()
    sources=[]
    rows=[]
    allowed=permitted()
    assert len(LINES)==BATCH
    for j,group in enumerate(LINES):
        if group in REPLAY:
            row,proof=repeat(folder,group,rng,code,block)
            sources.append(proof)
        else:
            row=produce(rng,group,encoder,draw,held,held_names,counts,receipts,allowed)
        assert row.shape==(WIDTH,) and row[0]==0 and row.dtype==np.dtype("<u2")
        assert not np.any(((row&ANSWER)==0)&((row&(GOLD|EDGE|FACT))!=0))
        rows.append(row)
        print(seed,j,group,int((row==0).sum()),int(((row&GOLD)>0).sum()),flush=True)
    pack=np.stack(rows)
    raw=(pack&CODE).tobytes()
    leaks=sum(int(pattern in raw) for pattern in block)
    assert leaks==0,leaks
    data=pack.tobytes()
    specs=dict(source=SOURCE,seed=seed,width=WIDTH,batch=BATCH,ticks=TICKS,steps=STEPS,
               counts=dict(counts),stream=receipts.hexdigest(),sha256=sha256(data).hexdigest(),
               test=mark(),holds=len(held),excluded_names=len(held_names),overlap=leaks,lines=LINES,
               skip=sha256(json.dumps(sorted(held)).encode()).hexdigest(),
               alphabet=code,parts=sources,bytes=len(data),
               linked=int(((pack&GOLD)>0).sum()),reply=int(((pack&ANSWER)>0).sum()),
               brief=int(((pack&FACT)>0).sum()),starts=int((pack==0).sum()),
               code={k:digest(Path(__file__).with_name(k+".py")) for k in (
               "refrain_lessons","refrain_pack","refrain_cases","book_rivals","book_lantern",
               "book_salon","book_storybank","book_mix","book_shelves","galley_lessons")})
    out=root/("v2refraindata"+str(seed))
    out.mkdir(exist_ok=True)
    publish_bytes(out/"stream.u16",data)
    publish_bytes(out/"settings.json",json.dumps(specs,sort_keys=True).encode())
    print("sealed",seed,len(held),leaks,specs["sha256"],specs["linked"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=(1,2,3))
    args=cli.parse_args()
    for i in args.seeds:
        create(args.root,i)
