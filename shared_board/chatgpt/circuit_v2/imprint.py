"""IMPRINT. Measure copied spans privately, preserving word positions as integers.

Use only for the fixed REFRAIN ordinary first responses. A match somewhere
in a lesson is not necessarily memorization. The absence of a match in this
limited slice of practice is not proof of originality.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterprint as lp
from refrain_cases import cases,mark,words,simple

MASK=4095
ANSWER=32768
TRIALS=("before","bare","once","four")
TITLES=("long","short")
SCENES=list(cases())
VOCAB="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"


def digest(file):
    with file.open("rb") as f:
        return sha256(f.read()).hexdigest()


def code():
    return {name:digest(Path(__file__).with_name(name+".py")) for name in
            ("imprint","letterprint","refrain_cases")}


def origin(root,tag,trial,task):
    sub=root/("v2refrain"+trial+tag)
    base=sub/("ordinary_"+task)
    doc=json.loads(base.with_suffix(".json").read_bytes())
    cfg=json.loads((sub/"settings.json").read_bytes())
    assert digest(sub/"settings.json")==doc["config"]
    assert cfg["model"]==doc["tag"]==tag and cfg["trial"]==trial and cfg["mark"]==mark()
    b=base.with_suffix(".private").read_bytes()
    assert sha256(b).hexdigest()==doc["sha256"]
    xs=json.loads(b)
    assert task==doc["mode"] and len(xs)==len(doc["rows"])==12
    for j,(x,r) in enumerate(zip(xs,doc["rows"],strict=True)):
        text=x["output"]["text"]
        assert r["text_hash"]==sha256(text.encode()).hexdigest()
        assert r["index"]==j and len(words(text))==r["nwords"]
        assert x["output"]["reason"]==r["end"]
    return doc,[x["output"]["text"] for x in xs]


def intervals(x):
    ids=x&MASK
    keep=((x&ANSWER)!=0)&(ids>=8)
    for a,b in np.flatnonzero(np.diff(np.r_[False,keep,False])).reshape(-1,2):
        yield (ids[a:b]-8).tolist()


def lessons(root,i):
    from tokenizers import Tokenizer
    base=root/("v2refraindata"+str(i))
    p=base/"stream.u16"
    meta=json.loads((base/"settings.json").read_bytes())
    assert meta["seed"]==i and meta["test"]==mark() and digest(p)==meta["sha256"]
    v=root/"v2books/edition1/alphabet.json"
    assert digest(v)==VOCAB==meta["alphabet"]
    lex=Tokenizer.from_file(str(v))
    for line in np.fromfile(p,dtype="<u2").reshape(16,-1):
        for tokens in intervals(line):
            yield words(lex.decode(tokens))


def context(text,example):
    tokens=re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?",text)
    seq=[w.lower() for w in tokens]
    assert seq==words(text)
    person=example["name"].lower()
    obj=example["obj"]
    tail=seq[-200:]
    proximity=any(w==obj and person in seq[max(900,j-50):j+51]
                  for j,w in enumerate(seq) if j>=900)
    caps=sum(x.lower()==obj and x[:1].isupper() for x in tokens)
    return dict(last_name=int(person in tail),last_object=int(obj in tail),
                last_both=int(obj in tail and person in tail),near_late=int(proximity),
                late_lower=sum(x==obj for x in tokens[900:]),object_caps=caps,
                occupation=int(example["job"] in seq))


def twins(s,t):
    left=words(s)
    right=words(t)
    j=next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b),min(len(left),len(right)))
    a=lp.spans({0:left},[right])[0][0]
    return dict(equal_text=int(s==t),equal_words=int(left==right),prefix=j,
                twin8=sum(lp.coverage(a)),twin_longest=max(a,default=0))


def practical(reply,ended):
    exact=simple(reply)
    return int(ended and exact in ("wait","i'll wait"))


def matches(counts):
    v=lp.coverage(counts)
    return dict(match8=sum(v),match12=sum(lp.coverage(counts,12)),
                longest=max(counts,default=0),opening=sum(v[:100]),later=sum(v[100:]))


def positions(counts):
    return [[int(j),int(k)] for j,k in enumerate(counts) if k>=8]


def recover(pairs,length):
    v=[0]*length
    for j,k in pairs:
        assert 0<=j<=length-8 and 8<=k<=length-j and not v[j]
        v[j]=k
    assert positions(v)==pairs
    return v


def build(root,seed,trials):
    tag="balladlarge"+str(seed)
    queries={}
    receipts={}
    for trial in trials:
        for task in TITLES:
            doc,texts=origin(root,tag,trial,task)
            record=trial+"_"+task
            receipts[record]=doc["sha256"]
            for j,s in enumerate(texts):
                queries[record+"_"+str(j)]=words(s)
    total={}
    for label,corpus in (("parent",lp.corpus(root)),("course",lessons(root,seed))):
        if label=="course" and trials==["before"]:
            continue
        subset={k:s for k,s in queries.items() if label=="parent" or not k.startswith("before_")}
        counts,turns,n=lp.spans(subset,corpus)
        total[label]=dict(words=n,turns=turns,lengths={k:positions(v) for k,v in counts.items()})
        print(seed,label,len(subset),turns,n,flush=True)
    for trial in trials:
        folder=root/("v2imprint"+trial+tag)
        out=folder/"positions.json"
        sources={}
        for label,stats in total.items():
            if label=="course" and trial=="before":
                continue
            sources[label]=dict(words=stats["words"],turns=stats["turns"],
                        lengths={k:v for k,v in stats["lengths"].items() if k.startswith(trial+"_")})
        pack=None if trial=="before" else digest(root/("v2refraindata"+str(seed))/"stream.u16")
        entry=dict(edition=lp.EXPECTED,pack=pack,study=mark(),code=code(),seed=seed,trial=trial,
                   replies={task:receipts[trial+"_"+task] for task in TITLES},sources=sources)
        b=(json.dumps(entry,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
        folder.mkdir(exist_ok=True)
        if out.exists():
            assert out.read_bytes()==b
        else:
            with out.open("xb") as f:
                f.write(b)
        print(trial,digest(out),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",type=int,choices=(1,2,3))
    parser.add_argument("trials",nargs="+",choices=TRIALS)
    args=parser.parse_args()
    build(args.root,args.seed,args.trials)
