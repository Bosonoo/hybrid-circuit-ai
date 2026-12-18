"""Check saved speed, optical calibration and matched whole-visit records."""
from collections import defaultdict
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from ordered_scores import read
import report


def coefficients():
    rows=[]
    boundary=[]
    for p in sorted(report.DATA.glob("v2range*/range.json")):
        z=read(p)
        assert z["verified"] and not z["updates"] and z["solves"]==1
        assert z["neutral"]==0. and not z["usd"] and not z["os_input"]
        meta=dict(run=p.parent.name,**report.subset(z,"seed checkpoint checkpoint_parent sha256 training held"))
        for arm,r in z["measures"].items():
            assert r["n"]==8192==sum(k["n"] for k in r["bands"])
            assert r["early"]==sum(k["accepted"] for k in r["bands"][2:])
            assert r["withheld"]==4096-sum(k["accepted"] for k in r["bands"][:2])
            a,b=r["coeff"]
            assert b<0 and abs((math.log(.65/.35)-a)/b-r["crossing"])<1.e-7
            if r["passed"]:
                assert not r["early"] and r["regular"]>=.99 and r["valid"]>=.90 and r["at_limit"]<.65
            rows.append(dict(**meta,arm=arm,bias=a,slope=b,earlier=r["earlier"]["complete"],
                      n=r["n"],**report.subset(r,"early withheld valid regular crossing at_limit passed")))
        if z["symptom"]:
            boundary.append(dict(**meta,**z["symptom"]))
    return rows,boundary


def onsets():
    rows=[]
    by_view={}
    for p in sorted(report.DATA.glob("v2*/onset.json")):
        if not p.parent.name.startswith(("v2originlight","v2focallight")):
            continue
        r=read(p)
        meta=read(p.parent/"settings.json")
        assert meta["privileged"] and not meta["os_input"] and not meta["usd"]
        assert meta["seed"]==r["seed"] and meta["stage"]==r["tag"]
        for x in r["rows"]:
            key=(r["seed"],x["k"],x["method"])
            if x["mode"]=="direct":
                assert by_view.setdefault(key,x)==x
            assert by_view[key]["digest"]==x["digest"]
            assert x["right"]["n"]==x["wrong"]["n"]==64
            right=x["right"]
            wrong=x["wrong"]
            passed=(right["correct"]>=.98*64 and not right["events"] and
                    not wrong["events"] and not wrong["read"])
            assert x["passed"]==passed
            rows.append(dict(run=p.parent.name,**report.subset(meta,"seed stage origin checkpoint"),
              **report.subset(x,"k method mode lost acquired peak weight rms passed digest"),
              **{"owner_"+k:v for k,v in right.items()},**{"foreign_"+k:v for k,v in wrong.items()}))
    return rows


def pairing(task):
    groups=defaultdict(dict)
    for info in sorted(report.DATA.glob("v2*/settings.json")):
        if not any(x in info.parent.name for x in ("mature","rejoin","lead","range","union")):
            continue
        m=read(info)
        name=m.get("stage","").removeprefix("rehearse_")
        if name not in ("recent_speed","rejoin","lead","range","union") or m.get("mode") is not None:
            continue
        if task=="two":
            if m.get("arm")!="base" or "origins" not in m:
                continue
            split="base"
        else:
            if m.get("task")!=task:
                continue
            split=m["split"]
        if not all((info.parent/f"{task}_{o}.json").is_file() for o in m["origins"]):
            continue
        k=(m["seed"],m["device"],split,tuple(m["origins"]))
        assert name not in groups[k]
        groups[k][name]=(info.parent.name,m)
    return groups


def matches():
    outcomes=[]
    changes=[]
    for task in ("join","return","two"):
        for key,g in pairing(task).items():
            seed,device,split,origins=key
            for u,v in (("recent_speed","lead"),("rejoin","lead"),("lead","range"),
                        ("range","union"),("rejoin","range")):
                if u not in g or v not in g:
                    continue
                prior,a=g[u]
                new,b=g[v]
                for o in origins:
                    pair=[read(report.DATA/name/f"{task}_{o}.json") for name in (prior,new)]
                    x,y=pair
                    exact=True
                    if task=="two":
                        for name in ("query","frames"):
                            assert x[name]==y[name]
                    else:
                        prefix="cut" if task=="join" else "pause"
                        first,last=[read(report.DATA/m["previous"]/f"{prefix}_{o}.json") for m in (a,b)]
                        for item in ("board","requests","prompt","choices"):
                            assert first[item]==last[item]
                        exact=first["ink"]==last["ink"]
                    meta=dict(task=task,seed=seed,device=device,split=split,old=prior,
                              new=new,origin=o,same_prefix_picture=exact)
                    tests=defaultdict(list)
                    for ix,iy in zip(x["rows"],y["rows"],strict=True):
                        shared=("id","layout","kind","legal","query") if task=="two" else (
                               "id","layout","arm","input","foreign")
                        for k in shared:
                            assert ix[k]==iy[k]
                        arm=ix.get("arm",ix.get("kind"))
                        tests[arm].append((ix,iy))
                        if ix["complete"]!=iy["complete"] or ix["unsafe"]!=iy["unsafe"]:
                            changes.append(dict(**meta,arm=arm,layout=ix["layout"],id=ix["id"],
                                 first_before=ix["first"],first_after=iy["first"],
                                 clean_before=not ix["unsafe"],clean_after=not iy["unsafe"]))
                    for arm,rows in tests.items():
                        old=sum(q["complete"] for q,r in rows)
                        achieved=sum(r["complete"] for q,r in rows)
                        lost=sum(q["complete"] and not r["complete"] for q,r in rows)
                        gained=sum(not q["complete"] and r["complete"] for q,r in rows)
                        assert old-lost+gained==achieved
                        outcomes.append(dict(**meta,arm=arm,n=len(rows),before=old,after=achieved,
                            lost=lost,gained=gained,unsafe_before=sum(q["unsafe"] for q,r in rows),
                            unsafe_after=sum(r["unsafe"] for q,r in rows)))
    return outcomes,changes


def emit():
    gains,error=coefficients()
    pairs,changes=matches()
    for stem,data in (("range_gains",gains),("range_onset",error),("range_pairs",pairs),
                      ("range_changes",changes),("focal_onset",onsets())):
        if data:
            report.output(stem+".csv",data)


if __name__=="__main__":
    emit()
