"""Recount CASTLINK numeric picks. Empty-cut runs only check the generators."""
from collections import defaultdict
from pathlib import Path
import csv
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import castlink_totals as t
from castlink_totals import c

HERE=Path(__file__).resolve().parent


def load(key):
    paths=sorted((HERE/"metrics").glob(f"castlink_{key}_[0-9][0-9].csv"))
    for j,p in enumerate(paths,1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf8",newline="")as f:
            for row in csv.DictReader(f):
                yield {k:(int(v)if v.removeprefix("-").isdigit()and len(v)<11 else v)for k,v in row.items()}


def check():
    challenge=[(0,1),(1,1),(1,2),(0,2)]
    assert challenge==t.decode(t.encode(challenge))
    other=[challenge[j^1] for j in range(4)]
    v=t.stats(other,challenge,challenge,1)
    assert v["spoils"]==v["tools"]==v["donor"]==4 and v["pairs"]==v["groups"]==0
    a=t.stats(challenge,challenge,other)
    assert a["repairs"]==a["pairs"]==4 and a["groups"]==1
    fits=list(load("fits"))
    seeds=sorted(set(r["seed"]for r in fits))
    z=defaultdict(list)
    for k in ("results","practice","checks","updates","lag"):z[k]=list(load(k))
    assert len(z["updates"])==len(fits)*c.STEPS
    assert len(z["checks"])==len(fits)*len(c.PANELS)
    assert len(fits)==4*len(seeds)and len(z["lag"])==3*len(seeds)
    assert len(z["practice"])==32*len(fits)and len(z["results"])==len(seeds)*19*len(c.PANELS)
    for i in (1,2,3):
        decks=c.decks(i)
        assert all(len(v)==48 for k,v in decks.items()if k!="lesson")
        if i not in seeds:continue
        course=c.practice(i)
        assert not set(s for s,p,d in course)&set(s for vs in decks.values()for s,p,d in vs)
        for a in c.MODES:
            def subset(k):
                return [r for r in z[k]if (r["seed"],r["arm"])==(i,a)]
            f,=[v for v in fits if v["seed"]==i and v["arm"]==a]
            assert f["params"]==(10089 if a=="gru"else 9945)
            assert f["state"]==(21 if a=="gru"else 888)
            assert f["init"]==i+c.SALT and f["ear"]==104
            assert c.stamp(course)==f["data"]
            for k in "initial step100 anchor restored fit final model exam replay".split():assert len(f[k])==64
            for k in ("pre","fit","exam","replay"):assert float(f["s_"+k])>0.
            updates=subset("updates")
            assert [v["n"]for v in updates]==list(range(1,c.STEPS+1))
            assert all(math.isfinite(float(v[w]))for v in updates for w in ("loss","norm"))
            assert all(0<=v["both"]<=min(v["people"],v["tools"])<=16 and
                       max(v["people"],v["tools"])<=16 for v in updates)
            if a!="gru":
                lag,=subset("lag")
                assert abs(sum(float(lag["distance"+str(k)])for k in range(1,7))-1)<1e-5
            checks=subset("checks")
            assert {v["panel"]for v in checks}==set(decks)
            for v in checks:
                assert v["deck"]==c.stamp(decks[v["panel"]]) and v["hidden"]==1
                assert all(0<=float(v[k])<.001 for k in ("serial","causal","pad"))
        t.score(z,i)
    for k in ("panels","learned","decision"):assert z[k]==list(load(k)),k
    print("CASTLINK",len(fits),"complete fits",z["decision"])


if __name__=="__main__":check()
