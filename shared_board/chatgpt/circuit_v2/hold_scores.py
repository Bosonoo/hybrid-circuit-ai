"""Verify the RGB-only HOLDPAGE forks and aggregate by shared prefix."""
from pathlib import Path
import sys
from hashlib import sha256
from statistics import median
from collections import Counter
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parcel_world import mark
from hold_world import plans,FIXTURE,MODES,CONDITIONS
import report


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def valid(row,drop):
    select=row["mode"]=="point"
    count=2 if select else 6+int(drop)
    return (row["submitted"] and row["exact"] and row["edits"]==(0 if select else 3)
            and row["presses"]==count==row["releases"] and row["arm"]==MODES.index(row["mode"])
            and row["planned"] and (select or row["prefix"]<row["focus"]<row["ticks"])
            and not any(row[k] for k in ("wrong","altered","misses","early","held","pending"))
            and row["failure"]!="overlap")


def review(path,s):
    assert digest(path)==s["sha"] and s["fixture"]==FIXTURE
    rows=s["rows"]
    used=set()
    expected={p["group"]:p for p in plans()}
    shared={}
    with np.load(path,allow_pickle=False) as acts:
        assert len(acts)==len(rows)
        for i,r in enumerate(rows):
            q=expected[r["group"]]
            a=acts["arr_"+str(i)]
            rev=r["rev"]
            key=(r["group"],rev)
            assert rev in (0,1)
            if r["mode"]=="prefix":
                assert not r["passed"] and not a.size and key not in shared
                shared[key]=None
                continue
            assert r["layout"]==q["layout"] and q["label"]==r["label"] and int(q["fresh"])==r["fresh"]
            case=(key,r["role"],r["mode"])
            assert case not in used and r["role"] in (0,1,2) and r["mode"] in MODES
            used.add(case)
            if q["label"]=="control":
                assert r["role"]==0 and r["mode"]=="copy"
            assert a.shape==(r["ticks"],3) and a.dtype==np.float32 and np.isfinite(a).all()
            assert 0<r["prefix"]<r["ticks"]<=640 and mark(a)==r["path"]
            assert np.all(np.linalg.norm(a[:,:2],axis=1)<=6.00001)
            assert np.all((0<=a[:,2])&(a[:,2]<=1))
            assert mark(a[:r["prefix"]+1])==r["commands"] and a[r["prefix"],2]<=.35
            value=tuple(r[k] for k in ("prefix","commands","lesson","screen","memory"))
            assert shared.setdefault(key,value)==value
            assert bool(r["passed"])==bool(valid(r,q["drop"]))
    assert len(shared)==64
    assert len(used)==sum(1 if expected[k[0]]["label"]=="control" else 9 for k,v in shared.items() if v is not None)
    return rows


def summary(rows):
    marks=[r for r in rows if r["mode"]!="prefix"]
    def count(label):
        return sum(r[label] for r in marks)
    typed=[r for r in marks if r["mode"]=="type"]
    return dict(visits=len(marks),planned=count("planned"),exact=count("exact"),success=count("passed"),
                routing=sum(r["arm"]==MODES.index(r["mode"]) for r in marks),
                direct=sum(r["direct"]==1 for r in typed),delayed=sum(r["delayed"]==1 for r in typed),
                fixed=sum(r["steady"]==1 for r in typed),presses=count("presses"),releases=count("releases"),
                held=count("held"),early=count("early"),pending=count("pending"),wrong=count("wrong"),
                misses=count("misses"),incorrect_edits=count("altered"),clocks=count("ticks"),
                median_ticks=median(r["ticks"] for r in marks) if marks else 0)


def tally(rows):
    all_groups=[]
    scores=[]
    for q in plans():
        group=q["group"]
        if group>=24:
            continue
        group_rows=[r for r in rows if r["group"]==group]
        test={k:int(sum(r["passed"] for r in group_rows if r["mode"]==k)==6) for k in MODES}
        all_groups.append(dict(group=group,label=q["label"],layout=q["layout"],novel=int(q["fresh"]),
                               **test,joint=int(all(test.values())),**summary(group_rows)))
    for k in (*MODES,"joint"):
        fields=[r for r in rows if r["group"]<24 and (k=="joint" or r["mode"]==k)]
        tests={x:sum(r[k] for r in all_groups if r["label"]==x) for x in CONDITIONS}
        scores.append(dict(mode=k,complete=sum(tests.values()),minimum=min(tests.values()),
                           fresh=sum(r[k] for r in all_groups if r["novel"]),**tests,**summary(fields)))
    controls=[r for r in rows if r["group"]>=24]
    all_ok=all(r["complete"]>=(20 if r["mode"]=="joint" else 21) and r["minimum"]>=3 for r in scores)
    extra=sum(r["passed"] for r in controls)
    clear=not any(r.get("held",0) or r.get("early",0) for r in rows)
    joined=sum(r["mode"]=="prefix" for r in rows)
    decision=dict(**{s["mode"]:s["complete"] for s in scores},control=extra,
                  held_or_early=int(not clear),missing_prefix=joined,passed=int(all_ok and extra==16 and clear and not joined))
    return all_groups,scores,decision


def emit():
    if not (report.DATA/"v2holdschool/receipt.json").is_file():
        return
    receipt=report.read("v2holdschool/receipt.json")
    assert receipt["array"]==digest(report.DATA/"v2holdschool/extra.npz") and receipt["fixture"]==FIXTURE
    tables={k:[] for k in ("steps","mode","banks","fits","visits","groups","panels","decisions","errors","runs")}
    tables["fixtures"]=[receipt]
    for seed in (1,2,3):
        lens="v2holdeye"+str(seed)
        if not (report.DATA/lens/"fit.json").exists():
            continue
        p=report.read(lens+"/fit.json")
        settings=report.read(lens+"/settings.json")
        assert all(p[k]==v for k,v in settings.items())
        assert p["weights"]==digest(report.DATA/lens/"lens.npz") and p["extra"]==receipt["array"]
        assert p["rows"][-1]["step"]==p["n"]==1600 and p["gate"][-1]["i"]==p["mode_steps"]==400
        tables["fits"].append(dict(**report.subset(p,"seed n rate batch optimizer clip device classes blank mode_steps params training weights more"),
                                    version=p["programs"]["hold_train"]))
        for r in p["rows"]:
            tables["steps"].append(dict(seed=seed,**r))
        for r in p["gate"]:
            tables["mode"].append(dict(seed=seed,**r))
        for kind,form in (("rc","pd4"),("gru","gp4")):
            info=dict(kind=kind,seed=seed)
            bank="v2holdmemory"+form+str(seed)
            m=report.read(bank+"/fit.json")
            assert digest(report.DATA/bank/"bank.npz")==m["weights"] and not m["changed"] and m["drift"]<.001
            tables["banks"].append(m)
            group="v2holdpage"+kind+str(seed)
            if not (report.DATA/group/"score.json").exists():
                continue
            s=report.read(group+"/score.json")
            assert s["eye"]==p["weights"] and m["weights"]==s["memory"] and s["kind"]==kind and s["seed"]==seed
            assert sha256((s["memory"]+s["hand"]+s["eye"]).encode()).hexdigest()==s["weights"]
            rows=review(report.DATA/group/"actions.npz",s)
            tables["runs"].append(dict(**info,**report.subset(s,"params weights hand memory eye sha elapsed"),**s["source"]))
            for r in rows:
                if r["mode"]!="prefix":
                    tables["visits"].append(dict(**info,**{k:v for k,v in r.items() if k not in ("lesson","screen","memory","commands")}))
            for cause,n in sorted(Counter(r["failure"] for r in rows).items()):
                tables["errors"].append(dict(**info,cause=cause,n=n))
            g,b,d=tally(rows)
            for label,ls in (("groups",g),("panels",b),("decisions",[d])):
                tables[label].extend(dict(**info,**r) for r in ls)
    for label,rows in tables.items():
        if rows:
            report.output("holdpage_"+label+".csv",rows)
    print("HOLDPAGE",len(tables["visits"]),len(tables["decisions"]))


if __name__=="__main__":
    emit()
