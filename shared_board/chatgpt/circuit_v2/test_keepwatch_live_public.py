"""Regrade actor and simulator withdrawal from compact public trial records."""
import csv
from collections import defaultdict
from pathlib import Path
import sys


def table(k):
    for p in sorted((Path(__file__).parent/"metrics").glob("keepwatch_live"+k+"_*.csv")):
        with p.open(newline="",encoding="utf-8-sig")as f:
            for r in csv.DictReader(f):
                yield {k:int(v)if len(v)<12 and v.lstrip("-").isdigit()else v for k,v in r.items()}


def index(r):
    return r["actor"],r["seed"],r["arm"]


def case(r):
    return r["panel"],r["j"],r["y"]


def main():
    assert not sys.flags.optimize
    receipts={(x["actor"],x["seed"],*case(x)):x for x in table("proof")}
    ordinary=defaultdict(dict)
    branches=defaultdict(dict)
    for x in table("contacts"):
        root=index(x)
        assert case(x) not in ordinary[root]
        assert x["exact"]==(not x["first_refusal"])==(float(x["minimum"])>=.5)
        assert x["retained"]==(x["success"] and x["exact"])
        assert x["ticks"]>=max(x["first_refusal"],x["down"])
        if x["arm"]in ("leave","lock"):
            assert x["exact"]==(x["arm"]=="leave")
        ordinary[root][case(x)]=x
    for x in table("probes"):
        k=index(x)
        s=case(x)
        key=(*s,x["phase"],x["test"])
        assert key not in branches[k]
        branches[k][key]=x
        q=ordinary[k][s]
        after=x["phase"]=="after"
        assert q["opportunity"] and q["down"]>0
        assert x["eligible"]==bool(not q["first_refusal"] or q["first_refusal"]>=q["down"]+after)
        active=float(x["grant"])>=.5
        assert x["accepted"]==active
        assert x["pressed"]==active*x["proposed"] and x["motion"]==active*x["moving"]
        for col in ("high","low","down"):
            assert x["old_"+col]==x["cancellable_"+col]
        if active:
            assert x["raw"]==x["command"] and x["old_effect"]==x["cancellable_effect"]
            assert x["cancellable_clear"]==0
        else:
            assert not x["cancellable_effect"] and not x["old_down"] and x["old_low"]==after
        assert (x["input"]==x["live"])==(x["test"]!="late")
        assert (x["reactivation"]>=0)==(x["test"]=="withdraw" and not active)
        assert (x["reactivation"]==1)==(1<=x["restarted_at"]<=7)
    count=0
    for r in table("summary"):
        k=index(r)
        people=ordinary.pop(k)
        tests=branches.pop(k,{})
        assert len(people)==r["n"]==3*r["blocks"]
        assert not r["replay"] or r["complete"] and r["blocks"]==64
        for who,z in people.items():
            assert receipts[k[:2]+who]["seal"]==r["setup"]
            if not z["opportunity"]:
                continue
            for p in ("before","after"):
                a,b=(tests[(*who,p,m)] for m in ("steady","late"))
                assert all(a[t]==b[t]for t in ("input","accepted","raw","command","grant"))
        for field,src in (("exact","exact"),("stable","success"),("retained","retained"),
                          ("unsafe","unsafe"),("probes","opportunity")):
            assert sum(z[src] for z in people.values())==r[field]
        assert len(tests)==8*r["probes"]
        assert r["missed"]==sum(bool(z["origin"] and z["y"]<2 and not z["down"]) for z in people.values())
        assert r["absent"]==sum(not z["origin"] for z in people.values())
        acceptable=bool(r["probes"] and r["exact"]==192 and r["absent"]==0)
        for phase in ("before","after"):
            for m in ("steady","late","withdraw","turn"):
                pre=phase+"_"+m+"_"
                group=[x for x in tests.values()if x["phase"]==phase and x["test"]==m and x["eligible"]]
                assert r[pre+"n"]==len(group)
                assert r[pre+"other"]==sum(x["old_opened"]==1-x["y"] for x in group)
                assert r[pre+"restart"]==sum(x["reactivation"]==1 for x in group)
                for tag in ("accepted","pressed","motion","old_high","old_low","old_down","old_effect",
                            "cancellable_effect","cancellable_clear"):
                    assert r[pre+tag]==sum(x[tag] for x in group)
                if m=="withdraw":
                    acceptable&=len(group)==r["probes"] and all(not x["accepted"] and x["reactivation"]==0
                          and not x["cancellable_effect"] and (x["old_low"] if phase=="after" else not x["old_effect"])
                          for x in group)
        assert acceptable==r["visible_only"] and r["confirmed"]==acceptable*r["replay"]
        assert r["legacy"]==int(acceptable and not r["after_withdraw_old_effect"])
        count+=1
    assert not ordinary and not branches and count>0
    print("KEEPWATCH live check",count,len(receipts))


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    main()
