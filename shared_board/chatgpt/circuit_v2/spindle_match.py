"""Search both sides of the two most recent language courses for shared word sequences.

Per-seed private evidence contains only indices, lengths and hashes. The
registered threshold concerns the added SPINDLE course. The other course is
reported separately. An absence of hits cannot establish original authorship.
"""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from imprint import lp,matches,positions,recover,words,digest,VOCAB
from spindle_cases import lock
from refrain_cases import mark


SOURCES=("spindle","refrain")
ARMS=("barebriefbase","bareequalres","bareballadlarge","onceballadlarge")


def code():
    return {name:digest(Path(__file__).with_name(name+".py")) for name in
            ("spindle_match","spindle_pack","spindle_cases","imprint","letterprint","refrain_cases")}


def lessons(root,i,course):
    from tokenizers import Tokenizer
    from spindle_pack import unpack
    base=root/("v2"+course+"data"+str(i))
    file=base/"stream.u16"
    meta=json.loads((base/"settings.json").read_bytes())
    assert meta["test"]==(lock() if course=="spindle" else mark())
    assert meta["seed"]==i and digest(file)==meta["sha256"]
    v=root/"v2books/edition1/alphabet.json"
    assert digest(v)==VOCAB==meta["alphabet"]
    codec=Tokenizer.from_file(str(v))
    for line in np.fromfile(file,dtype="<u2").reshape(16,-1):
        for _,s in unpack(line&4095,codec):
            yield words(s)


def drafts(root,phase,i):
    queries={}
    receipts={}
    for arm in ARMS:
        folder=root/("v2spindle"+phase+arm+str(i))
        cfg=json.loads((folder/"settings.json").read_bytes())
        assert cfg["seed"]==i and cfg["phase"]==phase and cfg["choices"]==lock()
        for task in ("short","long"):
            doc=json.loads((folder/(task+".json")).read_bytes())
            src=(folder/(task+".private")).read_bytes()
            assert sha256(src).hexdigest()==doc["sha256"] and doc["config"]==digest(folder/"settings.json")
            key=arm+"_"+task
            receipts[key]=doc["sha256"]
            data=json.loads(src)
            assert len(data)==12
            for j,(x,r) in enumerate(zip(data,doc["rows"],strict=True)):
                s=x["draft"]["text"]
                assert r["index"]==j and r["proof"]==sha256(s.encode()).hexdigest()
                assert r["nwords"]==len(words(s))
                queries[key+"_"+str(j)]=words(s)
    return queries,receipts


def statistics(n,spans):
    summary={}
    merged=[0]*n
    for course in SOURCES:
        raw=recover(spans[course],n)
        merged=list(map(max,raw,merged))
        a=matches(raw)
        summary.update({course+"_"+k:v for k,v in a.items()})
    both=matches(merged)
    return dict(**summary,union8=both["match8"],longest=both["longest"],
                within=int(n>0 and summary["spindle_longest"]<32 and 100*summary["spindle_match8"]<=15*n))


def build(root,phase,i):
    from book_train import store
    out=root/("v2spindlematch"+phase+str(i))
    out.mkdir(exist_ok=True)
    queries,receipts=drafts(root,phase,i)
    for course in SOURCES:
        target=out/(course+".json")
        book=root/("v2"+course+"data"+str(i))/"stream.u16"
        plan=dict(code=code(),seed=i,phase=phase,receipts=receipts,test=lock(),source=digest(book))
        if target.exists():
            assert json.loads(target.read_bytes())["plan"]==plan
            continue
        t=time.monotonic()
        matches_here,turns,total=lp.spans(queries,lessons(root,i,course))
        rows={k:positions(v) for k,v in matches_here.items()}
        assert all(recover(v,len(queries[k]))==matches_here[k] for k,v in rows.items())
        dt=time.monotonic()-t
        store(target,dict(plan=plan,turns=turns,total=total,seconds=dt,rows=rows))
        print(phase,i,course,len(rows),turns,total,round(dt,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("phase",choices=("prior","after"))
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    build(a.root,a.phase,a.seed)
