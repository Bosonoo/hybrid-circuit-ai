"""Search generated and delivered drafts from the same start against three lesson streams."""
from pathlib import Path
from hashlib import sha256
import sys
import argparse
import time
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quarto_run import folder,index,subjects,FAMILIES,COURSES,LOCK,signature
from orchard_match import SOURCES,lessons,code as ancestor
from spindle_match import lp,words,positions,recover,digest,matches
from book_train import store


def key(c,f,i,j,way):
    return "_".join((c,f,str(i),str(j),way))


def drafts(root,i):
    data={}
    proofs={}
    for course in COURSES:
        for family in FAMILIES:
            out=folder(root,family,i,course,"live")
            cfg=json.loads((out/"settings.json").read_bytes())
            assert cfg["cases"]==LOCK
            for d in subjects():
                j=d["i"]
                f=out/("case"+str(j)+".json")
                record=json.loads(f.read_bytes())
                assert record["setup"]==signature(cfg) and record["i"]==j
                control=f.with_suffix(".private")
                assert digest(control)==record["control"]
                sent=out/(index(d,"draft")+".private")
                direct=json.loads(control.read_bytes())["draft"]
                row=record["rows"][0]
                assert row["stage"]=="draft" and digest(sent)==row["text"]
                assert sha256(direct.encode()).hexdigest()==row["control"]["text"]
                proofs[key(course,family,i,j,"receipt")]=digest(f)
                for way,text in (("physical",sent.read_bytes().decode("ascii")),("direct",direct)):
                    seq=words(text)
                    assert len(seq)==record[way]["words"]
                    data[key(course,family,i,j,way)]=seq
    assert len(data)==48 and len(proofs)==24
    return data,proofs


def code():
    return {**ancestor(),"quarto_match":digest(Path(__file__))}


def stats(n,rows,course):
    seq={k:recover(rows[k],n) for k in SOURCES}
    out={}
    for name,vec in (*seq.items(),("studied",list(map(max,seq["refrain"],seq[course]))),
                     ("union",list(map(max,*seq.values())))):
        counts=matches(vec)
        out[name+"_covered"]=counts["match8"]
        out[name+"_max"]=counts["longest"]
        out[name+"_pass"]=int(n>0 and 100*counts["match8"]<=15*n and counts["longest"]<32)
    return out


def build(root,i):
    dest=root/("v2quartomatch"+str(i))
    dest.mkdir(exist_ok=True)
    queries,receipts=drafts(root,i)
    for k in SOURCES:
        f=dest/(k+".json")
        book=root/("v2"+k+"data"+str(i))/"stream.u16"
        cfg=dict(code=code(),seed=i,receipts=receipts,lock=LOCK,source=digest(book))
        if f.exists():
            assert json.loads(f.read_bytes())["setup"]==cfg
            continue
        t=time.monotonic()
        scans,turns,total=lp.spans(queries,lessons(root,i,k))
        rows={q:positions(v) for q,v in scans.items()}
        assert rows.keys()==queries.keys()
        assert all(recover(v,len(queries[q]))==scans[q] for q,v in rows.items())
        elapsed=time.monotonic()-t
        store(f,dict(setup=cfg,turns=turns,total=total,seconds=elapsed,rows=rows))
        print("QUARTO",i,k,turns,total,len(rows),round(elapsed,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    build(a.root,a.seed)
