"""Recover potential source spans of all 192 same-seed drafts in one scan per course."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_match import (ARMS,SOURCES,lock,code as lineage,digest,words,lp,lessons,positions,recover)
from freshink_run import VIEWS


def code():
    return dict(lineage(),freshink_match=digest(Path(__file__)))


def drafts(root,view,i):
    queries={}
    receipts={}
    for arm in ARMS:
        folder=root/("v2freshink"+view+arm+str(i))
        cfg=json.loads((folder/"settings.json").read_bytes())
        assert cfg["seed"]==i and cfg["phase"]==view and cfg["choices"]==lock()
        for task in ("short","long"):
            doc=json.loads((folder/(task+".json")).read_bytes())
            src=(folder/(task+".private")).read_bytes()
            assert sha256(src).hexdigest()==doc["sha256"] and doc["config"]==digest(folder/"settings.json")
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
    out=root/("v2freshinkmatch"+str(i))
    out.mkdir(exist_ok=True)
    receipts={}
    queries={}
    for view in VIEWS:
        q,r=drafts(root,view,i)
        queries.update(q)
        receipts.update(r)
    assert len(queries)==192 and len(receipts)==16
    for course in SOURCES:
        target=out/(course+".json")
        book=root/("v2"+course+"data"+str(i))/"stream.u16"
        plan=dict(code=code(),seed=i,views=list(VIEWS),receipts=receipts,test=lock(),source=digest(book))
        if target.exists():
            assert json.loads(target.read_bytes())["plan"]==plan
            continue
        t=time.monotonic()
        matches_here,turns,total=lp.spans(queries,lessons(root,i,course))
        rows={k:positions(v) for k,v in matches_here.items()}
        assert all(recover(v,len(queries[k]))==matches_here[k] for k,v in rows.items())
        dt=time.monotonic()-t
        store(target,dict(plan=plan,turns=turns,total=total,seconds=dt,rows=rows))
        print("freshink",i,course,len(rows),turns,total,round(dt,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    build(a.root,a.seed)
