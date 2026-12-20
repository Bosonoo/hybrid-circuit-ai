"""Hash-backed search for phrase reuse in the 756 LONGVIEW drafts of one seed."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_match import digest,words,lp,positions,recover
from longview_run import ALL,ARMS,IDEAS,EXTRA,MODES,lock,mark,seal,identity
from hinge_match import lessons as hand,code as stage
from orchard_match import lessons as old,code as older

SOURCES=("hinge","refrain","orchard")
STORIES=(*IDEAS,*EXTRA)


def lessons(root,i,course):
    assert course in SOURCES
    yield from (hand if course=="hinge" else old)(root,i,course)


def code():
    return {**older(),**stage(),"longview_match":digest(Path(__file__))}


def source(view,arm,i,name):
    if view=="original" and name in STORIES:
        return Path("v2orchardplain"+arm+str(i))
    return Path("v2longview"+view+arm+str(i))


def conditions(view):
    return (*STORIES,*(MODES[:1] if view=="original" else MODES))


def plan(i,receipts,key):
    return dict(code=code(),seed=i,views=list(ALL),reserve=mark(),receipts=receipts,
        test=lock(),challenge=identity(),hinge=seal(),source=key)


def drafts(root,view,i):
    queries={}
    receipts={}
    for arm in ARMS:
        folder=root/source(view,arm,i,"untouched")
        cfg=json.loads((folder/"settings.json").read_bytes())
        assert cfg["seed"]==i and cfg["phase"]==view and cfg["challenge"]==identity()
        assert cfg["test"]==seal() and cfg["choices"]==lock() and cfg["supplement"]==mark()
        for task in conditions(view):
            where=root/source(view,arm,i,task)
            old=json.loads((where/"settings.json").read_bytes())
            assert old["origin"]==cfg["origin"] and old["raw"]==cfg["raw"]
            assert old["version"]==arm[:4] and old["model"]==arm[4:]+str(i)
            assert old["phase"]==("plain" if where!=folder else view)
            doc=json.loads((where/(task+".json")).read_bytes())
            assert doc["mode"]==task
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
    out=root/("v2longviewmatch"+str(i))
    out.mkdir(exist_ok=True)
    receipts={}
    queries={}
    for view in ALL:
        q,r=drafts(root,view,i)
        queries.update(q)
        receipts.update(r)
    assert len(queries)==756 and len(receipts)==63
    for course in SOURCES:
        target=out/(course+".json")
        book=root/("v2"+course+"data"+str(i))/"stream.u16"
        stamp=plan(i,receipts,digest(book))
        if target.exists():
            assert json.loads(target.read_bytes())["plan"]==stamp
            continue
        t=time.monotonic()
        matches_here,turns,total=lp.spans(queries,lessons(root,i,course))
        rows={k:positions(v) for k,v in matches_here.items()}
        assert all(recover(v,len(queries[k]))==matches_here[k] for k,v in rows.items())
        dt=time.monotonic()-t
        store(target,dict(plan=stamp,turns=turns,total=total,seconds=dt,rows=rows))
        print("longview",i,course,len(rows),turns,total,round(dt,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    build(a.root,a.seed)
