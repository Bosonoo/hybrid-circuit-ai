"""Reconcile the selected case with the full desk and word-sequence scans."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from tailpress_focus import (info,TAG,SEED,COURSE,CASE,code,SOURCES,key,digest,
          LOCK,signature,matches,recover,folder,index)
from tailpiece_match import key as direct_key,stats
from tailpress_scores import sources

ROOT=report.DATA


def emit():
    p=Path("v2tailpressfocus")
    if not (ROOT/p/"result.json").exists():
        print("TAILPRESS case pending")
        return
    cfg=report.read(p/"settings.json")
    out=report.read(p/"result.json")
    home,doc,d,queries,counts=info(ROOT)
    assert cfg["counts"]==counts and cfg["cases"]==LOCK and cfg["code"]==code()
    assert out["settings"]==signature(cfg)
    for key0,expected in (("family",TAG),("course",COURSE),("seed",SEED),("i",CASE)):
        assert cfg[key0]==expected==out[key0]
    assert out["words"]==len(queries["new"])
    assert out["steps"]==sum(v["ticks"]+v["used"] for v in doc["rows"] if v["attempted"])
    assert out["complete"]==sum(v["complete"] for v in doc["rows"])
    raw={}
    scanned=sources(SEED,{})
    records=[]
    for k in SOURCES:
        q=p/(k+".json")
        r=report.read(q)
        assert r["settings"]==out["settings"] and digest(ROOT/q)==out["scans"][k]
        earlier=report.read(Path("v2quartomatch"+str(SEED))/q.name)
        assert r["source"]==earlier["setup"]["source"]
        assert (r["size"],r["lines"])==(earlier["total"],earlier["turns"])
        raw[k]=r["positions"]
        assert raw[k]["old"]==earlier["rows"][key(COURSE,TAG,SEED,CASE,"physical")]
        if scanned:
            assert raw[k]["new"]==scanned[k][direct_key(TAG,COURSE,CASE,"select")]
    for v in ("old","new"):
        n=len(queries[v])
        seen={k:z[v] for k,z in raw.items()}
        sm=stats(n,seen,COURSE)
        joint=matches(list(map(max,*(recover(x,n) for x in seen.values()))))
        assert joint==out["full"][v]
        if v=="new":
            direct=matches(recover(seen[COURSE],n))
            assert all(out[k]==v0 for k,v0 in direct.items())
        loc=folder(ROOT,TAG,SEED,COURSE,"live") if v=="old" else home
        base=loc.relative_to(ROOT)
        incident=report.read(base/("case"+str(CASE)+".json"))
        assert digest(loc/("case"+str(CASE)+".json"))==counts[v]["checked"]
        records.append(dict(family=TAG,seed=SEED,course=COURSE,i=CASE,version=v,
                       ticks=sum(r["ticks"]+r["used"] for r in incident["rows"] if r["attempted"]),
                       **counts[v],**sm,**{"any_"+k:x for k,x in joint.items()},
                       checked_full_scan=1 if v=="old" else int(bool(scanned)),
                       replay=digest(loc/("replay"+str(CASE)+".json")),
                       focus=digest(ROOT/p/"result.json")))
    report.output("tailpress_focus.csv",records)
    print("TAILPRESS case",len(records),bool(scanned))


if __name__=="__main__":
    emit()
