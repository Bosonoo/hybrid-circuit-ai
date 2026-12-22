"""CHAPTERMARK. Offline census. Outputs contain only measurements and digests."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chaptermark_cases as task
from chaptermark_cases import N,PANEL,COURSES,PARENTS,signature

LOCK="09ef99da4e3a0981f56507bd8de67cf547a7928f482fa838f6189806ae0874fc"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def keep(p,value):
    if p.is_file():
        assert value==read(p)
        return
    tmp=p.with_suffix(".pending")
    with tmp.open("x",encoding="utf8",newline="\n") as f:
        json.dump(value,f,sort_keys=True,allow_nan=False)
        f.write("\n")
    assert not p.exists()
    tmp.rename(p)


def folder(h,a,i,k):
    return h/("v2chaptermark"+k+a+str(i))


def source(h,a,i,k):
    return h/("v2scriptoriumrollgraph"+k+a+str(i))


def config(h,a,i,k,get=read):
    assert not sys.flags.optimize and task.seal()==LOCK
    assert a in PARENTS and i in (1,2,3) and k in COURSES
    p=source(h,a,i,k)
    c=get(p/"restart.json")
    assert c["setup"]==digest(p/"settings.json")
    refs={}
    for panel in PANEL:
        r=get(p/(panel+".json"))
        stamp=c["parts"][panel]
        assert r["settings"]==c["setup"] and r["proof"]==digest(p/(panel+".private"))
        assert stamp["source"]==digest(p/(panel+".json"))
        assert r["part"]==panel and stamp["matches"]==[signature(x["witness"]) for x in r["replay"]]
        refs[panel]=dict(public=stamp["source"],protected=r["proof"])
    return dict(writer=a,seed=i,course=k,lock=LOCK,inputs=refs,origin=c["setup"],
        replay=digest(p/"restart.json"),code=digest(Path(__file__)),cases=digest(Path(task.__file__)))


def select(p,panel,reverse=False):
    docs=read(p/(panel+".private"))
    assert len(docs)==2 and all(len(x)==N for x in docs)
    numbers=[]
    for j in (reversed(range(N)) if reverse else range(N)):
        history=[x[j] for x in docs]
        numbers.extend(r for r,z in task.select(panel,j,history))
    return sorted(numbers,key=lambda x:(x["j"],x["kind"]))


def result(path,rows):
    return dict(settings=digest(path/"settings.json"),pairs=rows,totals=task.total(rows),
                evidence=signature(rows))


def proof(p,d):
    return dict(source=digest(p/"result.json"),inputs=digest(p/"settings.json"),
                evidence=signature(d["pairs"]),count=len(d["pairs"]))


def check(h,a,i,k,repeat):
    p=folder(h,a,i,k)
    if repeat:
        assert (p/"result.json").exists()
    p.mkdir(exist_ok=True)
    keep(p/"settings.json",config(h,a,i,k))
    ordered=PANEL[::-1] if repeat else PANEL
    table={t:select(source(h,a,i,k),t,repeat) for t in ordered}
    d=result(p,[r for panel in PANEL for r in table[panel]])
    keep(p/"result.json",d)
    if repeat:
        keep(p/"restart.json",proof(p,d))
    print(a,i,k,repeat,[(r["available"],r["both_long"],r["beyond"]) for r in d["totals"] if r["held"]],flush=True)


def run(h,phase):
    assert phase in ("first","again") and sys.flags.isolated
    for i in (1,2,3):
        for a in PARENTS:
            for k in ("open","early"):
                check(h,a,i,k,phase=="again")


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
