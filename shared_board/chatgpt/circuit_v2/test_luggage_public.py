"""Public checks for LUGGAGE. Only the listed class answers are gradeable."""
from collections import defaultdict
from pathlib import Path
import csv
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import luggage_cases as c
import luggage_totals as t


def load(k):
    paths=sorted((Path(__file__).resolve().parent/"metrics").glob("luggage_"+k+"_[0-9][0-9].csv"))
    for n,p in enumerate(paths,1):
        assert p.stem.endswith("_%02d"%n)
        with p.open(encoding="utf8",newline="")as f:
            rows=[{k:int(v)if v.isdigit()and len(v)<10 else v for k,v in row.items()}for row in csv.DictReader(f)]
        assert 1<=len(rows)<=900
        yield from rows


def test():
    assert not sys.flags.optimize
    assert t.decode(t.encode([list(r)for r in t.EXPECTED]))==[list(r)for r in t.EXPECTED]
    yes,solved,groups,moved,_=t.identify(t.EXPECTED)
    assert (yes["passed"],len(solved),len(groups),len(moved),yes["different"])==(1,64,8,32,16)
    wrong=[t.EXPECTED[j^4]for j in range(64)]
    no=t.identify(wrong)[0]
    assert (no["donor"],no["passed"],no["quartets"],no["stationary"])==(32,0,0,32)
    for p in c.PANELS:
        for k in t.REFERENCE:
            naive=t.identify(c.shortcuts(p,k,0))[0]
            assert not naive["passed"]and not naive["quartets"]
    courses=list(load("courses"))
    seeds=[z["seed"]for z in courses]
    assert sorted(set(seeds))==seeds and set(seeds)<={1,2,3}
    data=defaultdict(list,courses=courses,answers=list(load("answers")))
    runs=list(load("runs"))
    assert len(runs)==4*len(seeds)
    trace=defaultdict(list)
    for u in load("steps"):
        assert all(math.isfinite(float(u[f]))and float(u[f])>=0 for f in ("loss","norm"))
        assert 0<=8*u["all8"]<=u["answers"]<=128
        trace[u["seed"],u["arm"]].append(u)
    assert set(trace)=={(i,a)for i in seeds for a in c.ARMS}
    assert len(data["answers"])==170*len(seeds)
    world=[]
    for i in seeds:
        a=next(v for v in courses if v["seed"]==i)
        assert a==dict(seed=i,**c.course(i))
        book=c.vocabulary(i)
        world.extend(dict(seed=i,**c.information(p,book))for p in c.PANELS)
        group={u["arm"]:u for u in runs if u["seed"]==i}
        assert set(group)==set(c.ARMS)
        assert len(set(group[k]["initial"]for k in c.ARMS[:-1]))==1
        assert max(u["params"]for u in group.values())<1.02*min(u["params"]for u in group.values())
        for name,r in group.items():
            assert r["initial"]!=r["model"]and float(r["delta"])<.001
            assert all(len(r[k])==64 for k in ("weight","checkpoint","initial","code","pre","fit","exam","replay","model","plan"))
            x=trace[i,name]
            assert [(v["leg"],v["step"])for v in x]==[(0,j)for j in range(1,111)]+[(1,j)for j in range(101,c.STEPS+1)]
            assert [dict(v,leg=1)for v in x[100:110]]==x[110:120]
        t.check(data,i)
    assert world==list(load("worlds"))
    for k in ("panels","factors","overall","decision"):assert data[k]==list(load(k)),k
    print("LUGGAGE",len(runs),data["decision"])


if __name__=="__main__":test()
