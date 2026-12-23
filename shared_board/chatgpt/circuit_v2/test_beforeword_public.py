"""Check every published BEFOREWORD denominator and paired decision."""
import csv
from pathlib import Path
import math
from statistics import median
import sys


def data(stage):
    base=Path(__file__).resolve().parent/"metrics"
    return [r for f in sorted(base.glob("beforeword_"+stage+"_*.csv"))for r in csv.DictReader(f.open(encoding="utf8"))]


def match(z):
    return z["actor"],z["seed"],z["form"]


def key(r):
    return *match(r),int(r["j"]),int(r["d"])


def close(x,y):return math.isclose(float(x),float(y),abs_tol=1.e-10,rel_tol=1.e-8)


def main():
    panels=data("panels")
    rows=data("cases")
    points=data("read")
    tests=data("effect")
    authors=data("authors")
    actors={(x["actor"],x["seed"])for x in authors}
    assert actors and len(actors)==len(authors)
    assert len(panels)==2*len(actors) and {match(z)for z in panels}=={(*k,s) for k in actors for s in ("common","novel")}
    assert len(rows)==len(panels)*96 and len(data("inputs"))==len(actors)*16
    issued={(*key(x),x["arm"]):x for x in points}
    effects={(*match(x),x["arm"]):x for x in tests}
    assert len(issued)==len(points)==6*sum(int(t["eligible"])for t in rows)
    assert len(effects)==len(tests)==6*len(panels)
    for panel in panels:
        cases=[z for z in rows if match(z)==match(panel)]
        assert {key(t)[-2:]for t in cases}=={(a,b) for a in range(24)for b in range(4)}
        selected=[]
        for row in cases:
            a,b=({int(row[k+str(j)])for j in range(2)}-{-1}for k in ("good","bad"))
            assert not a&b
            ok=bool(int(row["site"])>=0 and not int(row["ambiguous"])and a and b)
            assert bool(int(row["eligible"]))==ok
            if not ok:continue
            selected.append(key(row))
            assert len(row["states"])==64
            base=issued[*key(row),"linked"]
            control=issued[*key(row),"repeat"]
            assert all(v==control[k]for k,v in base.items() if k!="arm")
        n=len(selected)
        assert n==int(panel["eligible"])
        stats={}
        def values(arm):return [issued[*x,arm] for x in selected]
        for arm in ("base","linked","permuted","exchange","role","repeat"):
            a=values(arm)
            scores=[(1 if abs(float(x["gap"]))<=1.e-6 else 2*int(float(x["gap"])>0))for x in a]
            assert scores==[int(t["result"])for t in a]
            stats[arm]=sum(scores)
            e=effects[*match(panel),arm]
            assert int(e["points2"])==int(panel[arm])==sum(scores)and int(e["n"])==n
            assert int(e["improved"])==sum(int(z["result"])>r for z,r in zip(values("linked"),scores))
            assert int(e["spoiled"])==sum(int(z["result"])<r for z,r in zip(values("linked"),scores))
            assert close(e["median_mass"],median(float(t["both"])for t in a) if n else 0)
            assert int(e["absolute"])==sum(t["allowed"]=="True"for t in a)
        delta=[float(a["gap"])-float(b["gap"])for a,b in zip(values("linked"),values("exchange"))]
        gap=median(delta) if n else 0
        assert close(panel["gap"],gap)
        best=max(stats["base"],stats["permuted"])
        l=stats["linked"]
        ok=n>=16 and l>=1.3*n and (l-best)*5>=n and gap>=.5 and (l-stats["exchange"])*10>=3*n and 5*abs(l-stats["role"])<=n
        assert int(panel["distribution"])==int(ok)
        assert int(panel["passed"])==int(ok and panel["matched"]=="1")
    print("BEFOREWORD",len(actors),"authors",len(rows),"prefixes",len(points)//6,"included",sum(int(z["passed"]) for z in panels),"passing panels")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"] and not sys.flags.optimize
    main()
