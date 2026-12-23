"""BACKLEAF. Pure recount of question scores and causal comparisons."""
from itertools import product
from math import isfinite

PANELS=("repeat","further")
MODES=("none","empty","own","other")
QUESTIONS=("original","new","job","tool","quiet")


def counted(t,a,i):
    items=[z for z in t["rows"]if z["seed"]==i and z["arm"]==a]
    if not items:return
    panels=sorted({z["panel"]for z in items})
    assert set(panels)<=set(PANELS)
    idx={(z["panel"],z["j"],z["delay"],z["task"],z["mode"]):z for z in items}
    assert len(idx)==len(items)==len(panels)*4*2*5*4
    pairs=[]
    for panel,j,delay,f in product(panels,range(4),range(2),QUESTIONS):
        batch=[idx[panel,j,delay,f,k]for k in MODES]
        n,b,o,u=batch
        for field in ("before","target","heard","view","assigned","distinct","donor"):
            assert len({z[field]for z in batch})==1
        for z in batch:
            assert z["ended"]in(0,1)and 1<=z["n"]<=192
            assert isfinite(z["confidence"])and 0<z["confidence"]<=1
            assert isfinite(z["entropy"])and 0<=z["entropy"]<=9
            assert z["assigned"]==int(bool(z["target"]))
            assert z["distinct"]==int(bool(z["target"]and z["donor"]and z["target"]!=z["donor"]))
            assert z["right"]==int(z["ended"]and (z["blank"]if f=="quiet"
                    else z["assigned"]and z["reply"]==z["target"]))
        row=dict(seed=i,arm=a,panel=panel,j=j,delay=delay,task=f,
            known=n["assigned"],different=n["distinct"],read=o["exact"],clear=o["view"],
            confidence=n["confidence"],entropy=n["entropy"],
            **{k:z["right"]for k,z in zip(MODES,batch)})
        row.update(repaired=int(o["right"]and not n["right"]),
            spoiled=int(n["right"]and not o["right"]),
            strict=int(o["right"]and not (n["right"]or b["right"]or u["right"])
                       and o["exact"] and o["view"] and o["characters"]>0),
            follows=int(u["distinct"]and u["ended"]and u["reply"]==u["donor"]),
            switches=int(u["distinct"]and u["ended"]and u["reply"]==u["donor"]and o["right"]),
            identical=int(o["issued"]==n["issued"]))
        pairs.append(row)
    t["pairs"].extend(pairs)
    who=dict(seed=i,arm=a)
    def count(rows,k):return sum(z[k]for z in rows)
    def add(rows):
        return {k:count(rows,k)for k in ("known","different","read","clear",*MODES,
                "repaired","spoiled","strict","follows","switches","identical")}
    for p,d in product(panels,(0,1)):
        for f in QUESTIONS:
            rows=[z for z in pairs if z["panel"]==p and z["delay"]==d and z["task"]==f]
            assert len(rows)==4
            t["cells"].append(dict(**who,panel=p,delay=d,task=f,n=len(rows),**add(rows)))
    if set(panels)!=set(PANELS):return
    names=[z for z in pairs if z["task"]in QUESTIONS[:2]]
    now=[z for z in names if z["delay"]==0]
    later=[z for z in names if z["delay"]==1]
    other=[z for z in pairs if z["task"]in ("job","tool")]
    quiet=[z for z in pairs if z["task"]=="quiet"]
    assert (len(now),len(later),len(other),len(quiet))==(16,16,32,16)
    for d,rows in enumerate((now,later,other,quiet)):
        t["counts"].append(dict(**who,part=("now","later","earlier","quiet")[d],n=len(rows),**add(rows)))
    for d,rows in enumerate((now,later)):
        # Pair all real repairs with all other opportunities. Half credit
        # for ties. Absence of either class is not evidence of ranking.
        yes=[z for z in rows if z["repaired"]]
        no=[z for z in rows if not z["repaired"]]
        for label,sign in (("confidence",-1),("entropy",1)):
            v=[sign*(y[label]-n[label])for y,n in product(yes,no)]
            wins=sum(b>0 for b in v)
            ties=sum(b==0 for b in v)
            t["ordering"].append(dict(**who,delay=d,signal=label,repairs=len(yes),
                   comparisons=len(v),wins=wins,ties=ties,credit=(2*wins+ties)/(2*len(v))if v else -1.))
    def net(rows):return count(rows,"own")-count(rows,"none")
    a0=count(later,"own")-count(later,"empty")
    s=count(later,"strict")
    harm=count(quiet,"spoiled")
    decision=net(later)>=4 and a0>=4 and s>=3 and not harm and net(other)>=-1 and net(now)>=-1
    t["decision"].append(dict(**who,after=net(later),over_empty=a0,strict=s,
          extra=harm,retain=net(other),immediate=net(now),meets=int(decision)))
