"""Recover potential source spans of all 576 same-seed drafts in one scan per course."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_match import (ARMS,lock,code as lineage,digest,words,lp,lessons as previous,positions,recover)
from hinge_run import VIEWS,ALL,EXTRA,IDEAS,mark,seal
from imprint import VOCAB
import numpy as np

SOURCES=("hinge","refrain","spindle")


def lessons(root,i,course):
    if course!="hinge":
        yield from previous(root,i,course)
        return
    from tokenizers import Tokenizer
    from spindle_pack import unpack
    base=root/("v2hingedata"+str(i))
    file=base/"stream.u16"
    meta=json.loads((base/"settings.json").read_bytes())
    assert meta["test"]==seal() and meta["first"]==lock()
    assert meta["seed"]==i and digest(file)==meta["sha256"]
    v=root/"v2books/edition1/alphabet.json"
    assert digest(v)==VOCAB==meta["alphabet"]
    codec=Tokenizer.from_file(str(v))
    for line in np.fromfile(file,dtype="<u2").reshape(16,-1):
        for _,s in unpack(line&4095,codec):
            yield words(s)


def code():
    return dict(lineage(),hinge_match=digest(Path(__file__)))


def drafts(root,view,i):
    queries={}
    receipts={}
    for arm in ARMS:
        folder=root/(("v2orchard" if view=="original" else "v2hinge")+view+arm+str(i))
        cfg=json.loads((folder/"settings.json").read_bytes())
        assert cfg["seed"]==i and cfg["phase"]==view and cfg["choices"]==lock()
        assert cfg["supplement"]==mark()
        for task in (*IDEAS,*EXTRA):
            where=root/("v2spindleafter"+arm+str(i)) if view=="original" and task in IDEAS else folder
            doc=json.loads((where/(task+".json")).read_bytes())
            src=(where/(task+".private")).read_bytes()
            assert sha256(src).hexdigest()==doc["sha256"] and doc["config"]==digest(where/"settings.json")
            key=view+"_"+arm+"_"+task
            receipts[key]=doc["sha256"]
            data=json.loads(src)
            assert len(data)==12
            for j,(x,r) in enumerate(zip(data,doc["rows"],strict=True)):
                s=x["draft"]["text"]
                assert r["index"]==j and r["proof"]==sha256(s.encode()).hexdigest()
                assert r["nwords"]==len(words(s))
                queries[key+"_"+str(j)]=words(s)
    return queries,receipts


def build(root,i):
    from book_train import store
    out=root/("v2hingematch"+str(i))
    out.mkdir(exist_ok=True)
    receipts={}
    queries={}
    for view in ALL:
        q,r=drafts(root,view,i)
        queries.update(q)
        receipts.update(r)
    assert len(queries)==576 and len(receipts)==48
    for course in SOURCES:
        target=out/(course+".json")
        book=root/("v2"+course+"data"+str(i))/"stream.u16"
        plan=dict(code=code(),seed=i,views=list(ALL),reserve=mark(),receipts=receipts,test=lock(),source=digest(book))
        if target.exists():
            assert json.loads(target.read_bytes())["plan"]==plan
            continue
        t=time.monotonic()
        matches_here,turns,total=lp.spans(queries,lessons(root,i,course))
        rows={k:positions(v) for k,v in matches_here.items()}
        assert all(recover(v,len(queries[k]))==matches_here[k] for k,v in rows.items())
        dt=time.monotonic()-t
        store(target,dict(plan=plan,turns=turns,total=total,seconds=dt,rows=rows))
        print("hinge",i,course,len(rows),turns,total,round(dt,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    build(a.root,a.seed)
