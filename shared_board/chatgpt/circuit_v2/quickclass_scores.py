"""QUICKCLASS execution receipts. Publication contains numbers and hashes only."""
from pathlib import Path
import statistics
import math
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import quickclass as q
import blueleaf_quick as engine
from education_scores import has,indexed,w
from test_quickclass_public import verify


def collect(t,home,i):
    path=Path(f"v2blueleaf{i}")/q.SPLIT
    for mode,f in [("check","timed"),("end","fullspeed")]:
        cur=path/f"{f}.json"
        if not has(cur):continue
        r,h=indexed(cur)
        assert r["mode"]==mode and r["seed"]==i
        assert r["script"]==w.digest(Path(q.__file__))
        start,s=indexed(path/"record100.json")
        end,e=indexed(path/"record1000.json")
        assert r["source"]==s==end["prior"] and r["ending"]==e
        assert start["config"]==r["config"]==end["config"]
        assert len({u["proof"]for u in r["results"]})==1
        for rank,u in enumerate(r["results"]):
            times=u["training"]
            assert u["median"]==statistics.median(times[10:])
            assert len(times)==(64 if mode=="check" else 900)
            assert math.isclose(u["elapsed"],math.fsum(times[10:]))
            if mode=="end":assert end["proof"]==u["proof"]
            t["trials"].append(dict(seed=i,mode=mode,rank=rank,graph=int(u["accelerated"]),
                    base=s,goal=e,config=r["config"],seconds=r["elapsed"],hash=h,engine=r["script"],
                    compiled=u["compiled"],peak=u["peak"],degrees=u["temp"],calls=u["calls"],
                    median=u["median"],warm=u["elapsed"],mean=statistics.mean(times[10:]),
                    sd=statistics.pstdev(times[10:]),saving=r.get("saving",""),state=u["proof"]))
            for j,x in enumerate(times):
                t["ticks"].append(dict(seed=i,mode=mode,rank=rank,step=101+j,seconds=x))
    for arm in q.p.data.FILES:
        d=path.parent/arm
        for f in sorted((home/d).glob("fastblock*.json"),key=lambda f:int(f.stem[9:])):
            doc,h=indexed(d/f.name)
            assert doc["tests"]==engine.qualified(home)
            assert doc["wrapper"]==w.digest(Path(engine.__file__))and doc["engine"]==w.digest(Path(q.__file__))
            end,e=indexed(d/f"record{doc['end']}.json")
            assert doc["seed"]==i and doc["source"]==arm
            assert e==doc["record"] and end["prior"]==doc["previous"] and doc["start"]==end["start"]
            assert end["config"]==doc["config"]and doc["step"]==end["step"]
            assert doc["updates"]==sum(z["labels"]>0 for z in end["history"])
            t["blocks"].append(dict(**{k:v for k,v in doc.items()if k!="tests"},
                                proof=w.stamp(doc["tests"]),receipt=h))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):collect(t,report.DATA,i)
    verify(t)
    for k,rows in t.items():
        for j in range(0,len(rows),700):
            report.output("quickclass_%s_%03d.csv"%(k,1+j//700),rows[j:j+700])
    print("QUICKCLASS",[(k,len(x))for k,x in t.items()])


if __name__=="__main__":emit()
