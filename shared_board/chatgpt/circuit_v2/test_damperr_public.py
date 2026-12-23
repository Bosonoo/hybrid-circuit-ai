"""DAMPERR. Public recount needs standard Python only."""
from collections import defaultdict
from pathlib import Path
import csv
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damperr_totals as g
import test_damper_public as previous

TABLE=Path(__file__).resolve().parent/"metrics"


def value(v):
    if re.fullmatch("-?[0-9]{1,10}",v):return int(v)
    if re.fullmatch(r"-?[0-9]+[.][0-9]+(?:e[-+]?[0-9]+)?|-?[0-9]+e[-+]?[0-9]+",v):return float(v)
    return v


def read(stem):
    rows=[]
    for j,p in enumerate(sorted(TABLE.glob("damperr_"+stem+"_[0-9][0-9].csv")),1):
        assert p.name.endswith("_%02d.csv"%j)
        with p.open("r",encoding="utf8",newline="")as f:
            block=[{k:value(v) for k,v in r.items()}for r in csv.DictReader(f)]
        assert 0<len(block)<=700
        rows.extend(block)
    return rows


def test():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for name in ("fits","study","notices","votes","steps","earlier"):
        t[name]=read(name)
    seen=set()
    source=previous.read("decisions")
    parents=previous.read("study")
    for d in t["study"]:
        i=d["seed"]
        assert i in (1,2,3)and i not in seen
        seen.add(i)
        assert d["n"]==400 and d["steps"]==512 and d["batch"]==64 and d["rate"]==.0015
        assert d["old"]==137507 and d["extra"]==33024
        assert [r for r in source if r["seed"]==i and r["arm"]=="notice"]==[r for r in t["earlier"]if r["seed"]==i]
        p,=[r for r in parents if r["seed"]==i]
        assert d["parent"]==p["replay"] and d["images"]==p["layout"] and d["cases"]==p["cases"]
        fits=[r for r in t["fits"]if r["seed"]==i]
        assert len(fits)==12
        for arm in g.ARMS:
            subset=[r for r in fits if r["arm"]==arm]
            assert len(subset)==3 and len({r["inputs"]for r in subset})==len({r["labels"]for r in subset})==1
            assert len({r["exposure"]for r in subset})==1
            assert len({r["context"]for r in subset})==1
        assert len({r["order"]for r in fits if r["arm"]!="start"})==1
        assert len({r["inputs"]for r in fits})==len({r["labels"]for r in fits})==1
        assert len({r["context"]for r in fits})==3
        for kind in g.KINDS:
            assert len({r["initial"]for r in fits if r["kind"]==kind})==1
        for r in fits:
            assert all(len(r[k])==64 for k in ("initial","original","trained","fit","context"))
            assert (r["trained"]==r["initial"])==(r["arm"]=="start")
            steps=[x for x in t["steps"]if all(x[k]==r[k]for k in ("seed","kind","arm"))]
            assert [x["step"]for x in steps]==([]if r["arm"]=="start"else list(range(1,513)))
            if steps:
                assert steps[0]["first"]==0<steps[0]["last"]and min(steps[1]["first"],steps[1]["last"])>0
        g.recount(t,i)
    for k,n in (("fits",12),("steps",4608),("votes",47),("notices",4800),("earlier",3)):
        assert len(t[k])==n*len(seen)
    for k in ("changes","decisions","groups","retention","misread","comparison"):
        assert t[k]==read(k)
    print("DAMPERR",len(seen),"seed groups",len(t["notices"]),"interruptions",
          sum(r["gate"]for r in t["decisions"]),"gate passes")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    test()
