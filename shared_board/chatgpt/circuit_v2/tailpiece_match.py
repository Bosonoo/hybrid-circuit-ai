"""Compare every TAILPIECE story with each earlier practice stream. No text exports."""
from pathlib import Path
import json
from hashlib import sha256
import time
import sys
import argparse

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tailpiece_run import HELD,where,TREAT,ARMS,COURSE,digest,signature,store
from quarto_match import SOURCES,lessons,lp,words,positions,recover,stats,code as upstream


def key(f,c,j,mode):
    return "_".join((c,f,str(j),mode))


def drafts(root,i):
    queries={}
    receipts={}
    for c in COURSE:
        for f in ARMS:
            p=where(root,f,i,c)
            source=json.loads((p/"settings.json").read_bytes())
            meta=signature(source)
            final=json.loads((p/"result.json").read_bytes())
            assert final["settings"]==meta and source["fresh"]==HELD
            assert len(final["replies"])==30
            receipts[c+"_"+f]=digest(p/"result.json")
            for mode in TREAT:
                for j in range(4):
                    part=mode+str(j)
                    out=p/(part+".json")
                    r=json.loads(out.read_bytes())
                    v=out.with_suffix(".private")
                    assert digest(out)==final["replies"][part] and r["settings"]==meta
                    assert digest(v)==r["private"] and r["mode"]==mode and r["number"]==j
                    raw=json.loads(v.read_bytes())["draft"]
                    assert sha256(raw["content"].encode()).hexdigest()==raw["metrics"]["text"]
                    queries[key(f,c,j,mode)]=words(raw["content"])
    assert len(queries)==144 and len(receipts)==6
    return queries,receipts


def config(root,i,receipts,k):
    book=root/("v2"+k+"data"+str(i))/"stream.u16"
    a={**upstream(),"tailpiece_match":digest(Path(__file__))}
    return dict(code=a,seed=i,receipts=receipts,source=digest(book),held=HELD)


def build(root,i):
    dest=root/("v2tailpiecematch"+str(i))
    dest.mkdir(exist_ok=True)
    queries,receipts=drafts(root,i)
    for k in SOURCES:
        f=dest/(k+".json")
        cfg=config(root,i,receipts,k)
        if not f.is_file():
            start=time.monotonic()
            scans,turns,total=lp.spans(queries,lessons(root,i,k))
            rows={q:positions(v) for q,v in scans.items()}
            assert set(rows)==set(queries)
            assert all(recover(r,len(queries[q]))==scans[q] for q,r in rows.items())
            store(f,dict(setup=cfg,turns=turns,total=total,seconds=time.monotonic()-start,rows=rows))
        d=json.loads(f.read_bytes())
        assert d["setup"]==cfg and set(d["rows"])==set(queries)
        print("TAILPIECE",i,k,d["turns"],d["total"],len(d["rows"]),round(d["seconds"],1))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    build(a.root,a.seed)
