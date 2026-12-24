"""HOMEPORT. Contrast the eight rerolled visits in four matched pairs per fit.
Hash equality says the submitted texts were identical. Different hashes imply
a change in text, without implying that a fact or intention changed correctly.
"""
from pathlib import Path
from collections import Counter, defaultdict
import re, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table


def key(x):
    return tuple(x[k]for k in ("seed","arm","panel","case"))


def unique(name,branch=False):
    items={}
    for x in table("homeport",name):
        k=key(x)+(x["branch"],) if branch else key(x)
        assert k not in items
        items[k]=x
    return items


def count(emit=True):
    orders=unique("logs")
    turns=unique("turns",True)
    visits=unique("visits")
    assert orders.keys()==visits.keys()=={k[:4] for k in turns}
    answers=defaultdict(dict)
    for k,z in orders.items():
        seed,arm,panel,case=k
        assert panel in ("earlier","paired") and case in range(8) and seed in (1,2,3)
        v=visits[k]
        story=turns.get(k+("story",),{})
        assert v["submitted"]==story.get("sent",0)
        assert v["credible"]==v["submitted"]*z["structure"]
        assert v["event"]==story.get("passed",0)
        assert v["final"]==v["before"]*v["post"]
        if v["submitted"]:
            assert z["story"]==story["delivered"] and re.fullmatch("[a-f0-9]{64}",z["story"])
        data={n:v[n]for n in ("job","submitted","credible","event","own","requested","post","before","final")}
        data["art"]=data["own"]*data["requested"]
        for n in ("role","tool","action","signal","named_again"):
            data[n]=v["submitted"]*z[n]
        assert v["event"]<=min(data[n] for n in ("role","tool","action","signal","credible"))
        answers[seed,arm][panel,case]=data
    results={}
    for (seed,arm),instances in sorted(answers.items()):
        assert len(instances)==16
        paired=Counter()
        delta=Counter()
        for a in range(0,8,2):
            x=(seed,arm,"paired",a)
            y=(seed,arm,"paired",a+1)
            left=instances["paired",a]
            right=instances["paired",a+1]
            assert orders[x]["required"]!=orders[y]["required"]
            assert turns[x+("job",)]["target"]!=turns[y+("job",)]["target"]
            for n in left:
                paired[n]+=left[n]*right[n]
            if left["submitted"]*right["submitted"]:
                assert turns[x+("story",)]["target"]==turns[y+("story",)]["target"]
                same=orders[x]["story"]==orders[y]["story"]
                assert not (same and (left["role"]*right["role"] or left["tool"]*right["tool"]))
                paired["same"]+=int(same)
                paired["different"]+=int(not same)
            for v in (left,right):
                delta[v["job"],v["role"]]+=1
        assert paired["submitted"]==paired["same"]+paired["different"]
        assert sum(delta.values())==8
        rows=list(instances.values())
        assert sum(r["final"]for r in rows)<=sum(r["before"]for r in rows)
        jobs=[turns[seed,arm,panel,k,"job"] for panel,k in instances]
        observed=[z for z in jobs if z["visible"] and z["accepted"]==z["edge"]==1]
        stayed=[z for z in observed if z["result"]=="still" and z["mode"]==0 and
                not any(z[n]for n in ("active","proposed","effect","attempts",
                                       "applied","typed","sent","submitted","speech","contacts"))]
        if arm=="off":
            assert len(observed)==16 and sum(z["sent"]for z in jobs)==sum(z["passed"]for z in jobs)
            assert len(stayed)==(10,11,9)[seed-1]==16-sum(z["passed"]for z in jobs)
            assert sum(z["panel"]=="paired"for z in stayed)==(6,8,7)[seed-1]
        exposure=sum(r["submitted"]for r in rows)
        res=dict(delivered=exposure,opening_accepted=len(observed),opening_quiet=len(stayed),
            all16={n:sum(r[n]for r in rows) for n in rows[0]},
            both4=dict(paired),
            job_role=[delta[k]for k in ((1,1),(1,0),(0,1),(0,0))])
        results[seed,arm]=res
        if emit:print(seed,arm,res)
    return results


if __name__=="__main__":
    assert not sys.flags.optimize
    count()
