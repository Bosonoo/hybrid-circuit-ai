"""Look for recycled wording in the two closest courses. No text leaves this machine."""
from pathlib import Path
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from daybook_cases import TRIALS,lock,name,subjects
from daybook_evidence import proof
from spindle_match import SOURCES,positions,digest,lp,words,lessons,recover
from book_train import store


def mask(stage,arm,mode,j):
    return "_".join(map(str,(stage,arm,mode,j)))


def seal():
    return {n:digest(Path(__file__).with_name(n+".py")) for n in
            ("daybook_match","daybook_cases","spindle_match","imprint","letterprint","spindle_pack")}


def collect(root,i):
    queries={}
    signatures={}
    for arm in TRIALS:
        for stage in ("prior","after"):
            folder=root/("v2daybook"+stage+arm+str(i))
            cfg=json.loads((folder/"settings.json").read_bytes())
            assert cfg["cases"]==lock() and (cfg["stage"],cfg["arm"],cfg["seed"])==(stage,arm,i)
            for mode in (("short",) if stage=="prior" else ("short","long")):
                for d in subjects():
                    if mode=="long" and d["index"]:
                        continue
                    target=name(mode,d,"draft")
                    data=json.loads((folder/(target+".json")).read_bytes())
                    raw=(folder/(target+".private")).read_bytes()
                    k=mask(stage,arm,mode,d["index"])
                    assert data["text"]==proof(raw) and k not in queries
                    queries[k]=words(raw.decode("ascii"))
                    signatures[k]=proof(raw)
    assert len(queries)==100
    return queries,signatures


def run(root,i):
    out=root/("v2daybookmatch"+str(i))
    out.mkdir(exist_ok=True)
    questions,sources=collect(root,i)
    for course in SOURCES:
        p=out/(course+".json")
        corpus=root/("v2"+course+"data"+str(i))/"stream.u16"
        plan=dict(seed=i,cases=lock(),answers=sources,course=course,code=seal(),source=digest(corpus))
        if p.exists():
            assert json.loads(p.read_bytes())["plan"]==plan
            continue
        t0=time.monotonic()
        hits,total,n=lp.spans(questions,lessons(root,i,course))
        rows={k:positions(v) for k,v in hits.items()}
        assert set(rows)==set(questions) and all(recover(v,len(questions[k]))==hits[k] for k,v in rows.items())
        store(p,dict(plan=plan,turns=total,total=n,rows=rows,seconds=time.monotonic()-t0))
        print("DAYBOOK match",i,course,len(rows),total,n,round(time.monotonic()-t0,1),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]))
