"""Recheck CLEARTURN using only numeric public rows."""
from pathlib import Path
from collections import defaultdict
import csv
import re
import sys


def read(name):
    f=Path(__file__).resolve().parent/"metrics"/("clearturn_"+name+".csv")
    with f.open(encoding="utf8",newline="")as q:
        return [{k:int(v)if re.fullmatch(r"-?[0-9]{1,9}",v)else v for k,v in r.items()}for r in csv.DictReader(q)]


def key(r):
    return tuple(r[k]for k in ("actor","seed","j","site","k"))


def check():
    sets=read("packets")
    expected={(s["valid"],s["actor"],s["seed"]):s for s in sets}
    assert len(sets)==len(expected)
    stats={}
    data=defaultdict(dict)
    for r in read("words"):
        actor=r["valid"],r["actor"],r["seed"]
        group=data[(r["valid"],*key(r))]
        assert actor in expected and r["arm"]not in group and r["replay"]==expected[actor]["replay"]
        assert r["span"]<=r["limit"]and r["finished"]<=r["emitted"]
        assert not r["correct"] or r["eligible"]and r["finished"]and r["kind"]!="quiet"
        assert r["viewed"]<=r["requested"] and (r["requested"]==0 or not r["active"] or r["viewed"])
        group[r["arm"]]=r
    for (valid,*index),g in data.items():
        assert set(g)==set(("author","live","sham","first","later","both"))
        raw=g["author"]
        live=g["live"]
        echo=g["sham"]
        for item in g.values():
            assert all(item[k]==live[k]for k in ("path","screen","origin","plan","active","choice","ticks"))
        for k in ("ids","echo","first_conf","correct","emitted","finished","span","stale"):
            assert live[k]==echo[k]
        if not valid:continue
        old=data.get((0,*index))
        if old:
            for arm in ("author","live"):
                assert old[arm]["ids"]==g[arm]["ids"]
        for arm in ("first","later","both"):
            r=g[arm]
            allowed=r["kind"]!="quiet"and r["eligible"]and r["choice"]==r["plan"]==1
            stats[(*index,arm)]=(int(allowed and r["correct"]>live["correct"]),
                int(allowed and r["correct"]<live["correct"]),int(raw["correct"]),r)
    for s in sets:
        n=sum(k[:3]==(s["valid"],s["actor"],s["seed"])for k in data)
        assert n==s["trials"]<=25 and s["replay"]<=s["full"]
    changed=read("changes")
    assert len(stats)==len(changed)
    for z in changed:
        fix,loss,raw,r=stats[(*key(z),z["arm"])]
        assert (z["fixed"],z["spoiled"],z["restored"])==(fix,loss,fix*raw)
        assert z["later"]>=0 and z["eligible"]==r["eligible"]
    for d in read("decisions"):
        a=[entry for (*ix,arm),entry in stats.items()if ix[:2]==[d["actor"],d["seed"]] and arm==d["arm"]]
        assert len(a)==d["n"] and d["repairs"]==sum(f for f,*_ in a) and d["losses"]==sum(l for f,l,*_ in a)
        ok=[f*x for f,l,x,r in a if r["j"]==12 and r["k"] and r["kind"]=="ok"]
        assert len(ok)==d["new_ok"] and sum(ok)==d["restored"]
        assert d["candidate"]==int(len(a)==25 and d["replay"] and sum(ok)>=2)
    print("CLEARTURN",len(sets),"filesets",len(data),"branches including excluded",len(stats),"comparisons")


if __name__=="__main__":
    assert not sys.flags.optimize
    check()
