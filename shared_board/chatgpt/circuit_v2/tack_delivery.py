"""Secondary TACK read. Reconcile two paths and locate losses after command selection.

Use both public verification scripts first. Scores refer to TACK's unassisted
text before the mouse. The second, HANDOVER pass never generated the answer.
"""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from tack_counts import ARMS,PANELS,PAIRED,point,trace,pin


def key(row):
    # Request digests alone match the same question on either side of a story.
    i,j,p=row["seed"],row["n"],row["panel"]
    other=trace.key(i)[2*j+row["idx"]][p] if p not in PAIRED else None
    return i,j,p if other is None else "history",other,row["goal"],row["request"]


def reconcile(a,b):
    visits={}
    for r in b:
        if r["panel"] not in (*PAIRED,"history") or r["goal"]==0:continue
        if r["panel"]=="history"and r["goal"]==1:continue
        n=r["n"]if r["panel"]=="history"else None
        k=r["seed"],r["j"],r["panel"],n,r["goal"],r["request"]
        assert k not in visits
        visits[k]=r
    checks=set()
    for r in a:
        arm=r["arm"]
        if arm not in ("direct","repeat"):continue
        k=key(r)
        pred=visits[k]
        for tag in ("selected","cue","site","depth","drives","read","logical","gap",
                    "inner","opposite","expected"):
            field=dict(inner="internal",opposite="rival",expected="length").get(tag,tag)
            assert r[field]==pred[arm+"_"+tag],(k,tag,r[field],pred[arm+"_"+tag])
        assert (arm,k)not in checks
        checks.add((arm,k))
    assert len(checks)==960
    return len(checks)


def outcome(r):
    """Keep invalid, raw start, answer and true quiet separate."""
    if r["goal"]==1:
        return ("hold"if r["selected"]==1 else "release")+("_quiet"if r["quiet"]else "_attempt")
    ready=point(r)["full"]
    return ("ready"if ready else "other")+("_exact"if point(r)["true"]else
           "_idle"if r["quiet"]else "_invalid"if r["invalid"]else "_miss")


def run():
    assert not sys.flags.optimize
    data=list(rows("lines","tack"))
    earlier=list(rows("tests","handover"))
    seeds=sorted(set(q["seed"]for q in data)&set(q["seed"]for q in earlier))
    assert seeds
    for i in seeds:
        a=[r for r in data if r["seed"]==i]
        b=[r for r in earlier if r["seed"]==i]
        for name,part,column in (("handover",b,"tests"),("tack",a,"lines")):
            one,=[r for r in rows("runs",name)if r["seed"]==i]
            assert pin(part)==one[column]
        print(i,"identical reader checks",reconcile(a,b))
        for arm in ARMS:
            for p in PANELS:
                group=[r for r in a if r["arm"]==arm and r["panel"]==p]
                assert len(group)==(192 if p in PAIRED else 48)
                print(i,arm,p,dict(sorted(Counter(map(outcome,group)).items())))


if __name__=="__main__":run()
