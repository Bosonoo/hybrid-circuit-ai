"""LASTTAP. Replay raw thresholds after the simulator stops grading."""
from pathlib import Path
import sys
from collections import defaultdict
from hashlib import sha256
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lasttap_run import stats,cases,mark,FIXTURE,MODES
import report


def verify(data,source):
    assert data["fixture"]==FIXTURE and sha256(source.read_bytes()).hexdigest()==data["digest"]
    expected={p["group"]:p for p in cases(52303 if data["edition"]=="fresh" else 0)}
    visited=set()
    ix=0
    with np.load(source,allow_pickle=False) as tapes:
        for r in data["rows"]:
            assert ix==r["index"]
            a=tapes["arr_"+str(ix)]
            ix+=1
            status=(r["group"],r["rev"],r["role"],r["mode"])
            assert status not in visited
            visited.add(status)
            plan=expected[r["group"]]
            assert plan["layout"]==r["layout"] and plan["label"]==r["condition"]
            assert a.shape==(r["ticks"],3) and a.dtype==np.float32 and np.isfinite(a).all()
            assert r["ticks"]<=640 and r["commands"]==mark(a)
            assert r["mode"] in MODES and r["rev"] in (0,1) and r["role"] in range(3)
            point=r["mode"]=="point"
            ok=(r["exact"] and r["finished"] and r["edits"]==(0 if point else 3)
                and r["attempts"]==r["release"]==(2 if point else 6+int(plan["drop"]))
                and not any(r[k] for k in ("misses","early","waiting","button","incorrect")))
            assert bool(ok)==bool(r["passed"])
            if ok:
                assert r["prefix"]==mark(a[:r["split"]]) and a[r["split"],2]>=.65
                assert [t["test"] for t in r["tests"]]==["after","cancel"]
            else:
                assert not r["tests"]
            for t in r["tests"]:
                u=tapes["arr_"+str(ix)]
                ix+=1
                assert u.shape==(32,3) and np.isfinite(u).all() and u.dtype==np.float32
                assert all(t[k]==v for k,v in stats(u).items())
                assert t["quiet"]==int(not any(t[k] for k in ("levels","moving","remains","applied","changed","held")))
        assert len(visited)==72 and len(tapes)==ix


def emit():
    tables={s:[] for s in ("fits","jobs","visits","tails","counts","decisions","pairs")}
    for seed in (1,2,3):
        loc="v2lastlens"+str(seed)+"/fit.json"
        if (report.DATA/loc).exists():
            fit=report.read(loc)
            assert fit["seed"]==seed and fit["steps"]==400 and fit["params"]==1001
            assert fit["inputs"]==report.read("v2lastlensschool/receipt.json")["inputs"]
            for row in fit["rows"]:
                tables["fits"].append(dict(**{k:v for k,v in fit.items() if k!="rows"},**row))
        for kind in ("rc","gru"):
            old={}
            for stage in ("initial","revision","fresh"):
                tags=dict(kind=kind,seed=seed,edition=stage)
                source="v2lasttap"+stage+kind+str(seed)
                if not (report.DATA/source/"score.json").exists():
                    continue
                exp=report.read(source+"/score.json")
                assert all(exp[key]==value for key,value in tags.items())
                verify(exp,report.DATA/source/"actions.npz")
                tables["jobs"].append(dict(**tags,**report.subset(exp,"digest weights wall"),**exp["programs"]))
                counter=defaultdict(list)
                rows=exp["rows"]
                for r in rows:
                    tables["visits"].append(dict(**tags,**{k:v for k,v in r.items() if k!="tests"}))
                    keys=report.subset(r,"mode group rev role")
                    key=tuple(keys.values())
                    if stage=="initial":
                        old[key]=r
                    elif stage=="revision" and key in old:
                        j=old[key]
                        tables["pairs"].append(dict(kind=kind,seed=seed,**keys,
                           same=int(j["commands"]==r["commands"]),prior=j["passed"],after=r["passed"],
                           old_press=sum(a["down_edges"] for a in j["tests"]),now_press=sum(a["down_edges"] for a in r["tests"])))
                    for t in r["tests"]:
                        tables["tails"].append(dict(**tags,**keys,**t))
                        counter[r["mode"],t["test"]].append(t)
                for mode in MODES:
                    for test in ("after","cancel"):
                        sub=counter[mode,test]
                        totals={k:sum(r[k] for r in sub) for k in ("levels","down_edges","up_edges","remains","moving",
                                "path","applied","changed","travel","held","quiet")}
                        tables["counts"].append(dict(**tags,mode=mode,test=test,n=len(sub),scheduled=24,clocks=len(sub)*32,**totals))
                tails=[t for r in rows for t in r["tests"]]
                ok=sum(t["quiet"] for t in tails)
                tables["decisions"].append(dict(**tags,completed=sum(r["passed"] for r in rows),tails=len(tails),
                     attempted=sum(t["down_edges"] for t in tails),applied=sum(t["applied"] for t in tails),
                     quiet=ok,safe_observed=bool(tails and ok==len(tails)),passed=ok==144))
    for key,rows in tables.items():
        if rows:
            report.output("lasttap_"+key+".csv",rows)
    print("LASTTAP",len(tables["jobs"]),len(tables["visits"]),len(tables["tails"]))


if __name__=="__main__":
    emit()
