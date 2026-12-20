"""Scan previous lessons for exact eight-word spans in physically written drafts."""
import argparse
from pathlib import Path
import sys
import json
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_match import SOURCES,lp,digest,lessons,positions,recover,statistics,words,code
from book_train import store
from bookplater_train import LOCK


def drafts(root,i):
    receipts={}
    qs={}
    for mode,count in (("visit",12),("long",1)):
        d=root/("v2bookplater"+mode+"liveballadlarge"+str(i))
        assert json.loads((d/"settings.json").read_bytes())["cases"]==LOCK
        for j in range(count):
            tag="visit"+str(j)+"_0"
            raw=d/(tag+".private")
            data=json.loads((d/(tag+".json")).read_bytes())
            assert digest(raw)==data["text"]
            qs[mode+str(j)]=words(raw.read_bytes().decode("ascii"))
            receipts[mode+str(j)]=data["text"]
    return qs,receipts


def plan(root,i,receipt,k):
    return dict(seed=i,source=digest(root/("v2"+k+"data"+str(i))/"stream.u16"),
             receipts=receipt,code=dict(code(),bookplater_match=digest(Path(__file__))),cases=LOCK)


def build(root,i):
    out=root/("v2bookplatermatch"+str(i))
    out.mkdir(exist_ok=True)
    qs,receipt=drafts(root,i)
    for course in SOURCES:
        file=out/(course+".json")
        refs=plan(root,i,receipt,course)
        if file.exists():
            assert json.loads(file.read_bytes())["plan"]==refs
            continue
        start=time.monotonic()
        raw,turns,total=lp.spans(qs,lessons(root,i,course))
        rows={k:positions(v) for k,v in raw.items()}
        assert all(recover(rows[k],len(qs[k]))==raw[k] for k in rows)
        dt=time.monotonic()-start
        store(file,dict(plan=refs,rows=rows,total=total,turns=turns,seconds=dt))
        print(i,course,total,round(dt,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=(1,2,3))
    args=p.parse_args()
    build(args.root,args.seed)
