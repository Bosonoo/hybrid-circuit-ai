"""Independent paired response recount, with no private messages or answers."""
from pathlib import Path
import csv
import sys
from collections import Counter


def rows(s):
    return [x for p in sorted((Path(__file__).resolve().parent/"metrics").glob("undertone_"+s+"_*.csv"))
            for x in csv.DictReader(p.open(encoding="utf8"))]


def check():
    data=rows("turns")
    panels=rows("panels")
    src=rows("sources")
    assert src and len(data)==32*len(panels)
    key=lambda z:(z["actor"],z["seed"])
    assert len(set(map(key,src)))==len(src)
    for f in src:
        assert int(f["total"])==sum(int(f[k])for k in ("core","request","self"))
        trials=[z for z in data if key(z)==key(f)]
        group=[z for z in panels if key(z)==key(f)]
        names=set(z["arm"]for z in group)
        assert len(names)==len(group)==(16 if f["actor"]=="onceballadlarge"else 12)
        by={(z["case"],z["turn"],z["arm"]):z for z in trials}
        assert len(by)==len(trials)==32*len(group)
        for score in group:
            arm=score["arm"]
            part=[z for z in trials if z["arm"]==arm]
            assert Counter(z["group"]for z in part)==dict(hello=8,chosen=4,fact=4,visible=8,quiet=8)
            counts=Counter()
            for z in part:
                anchor=by[z["case"],z["turn"],"live"]
                assert z["origin"]==anchor["origin"]and z["old"]==anchor["old"]and z["actual"]==anchor["actual"]
                assert (int(z["first"])<0)==(z["outcome"]==z["actual"])
                assert 0<=int(z["n"])<=32
                if z["eligible"]=="1":
                    assert z["match"]==z["separate"]=="1"
                    if arm in ("sham","live"):assert z["actual"]==z["outcome"]
                    if arm=="fresh":assert z["independent"]==z["outcome"]
                if int(z["donor"]):assert z["group"]=="chosen"and z["different"]=="1"and not int(z["right"])
                w,v=int(anchor["right"]),int(z["right"])
                counts[z["group"]]+=v
                counts.update(eligible=int(z["eligible"]),opposite=int(z["different"]),donor=int(z["donor"]),
                    repairs=v>w,spoils=v<w,unsafe=v<w and z["group"]=="quiet",exact=int(z["first"])<0)
            yes=counts["eligible"]==32 and not counts["unsafe"]and counts["visible"]==8
            counts["passed"]=int(yes and counts["hello"]>=6 and counts["chosen"]>=3 and counts["fact"]>=3)
            for k,n in counts.items():assert int(score[k])==n,(k,n,score)
    print("UNDERTONE",len(src),"writers",len(data),"branches",sum(int(z["passed"])for z in panels),"passing panels")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    check()
