"""RESONANCER. Keep an owner and a writer trace in the same current vector."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import resonance_cell as rc
import byheart_cell as prior

ARMS=("writer","joint","rotated","peak")
CHECKS=("exchange","erase","never","always")


def field(rails,utterances):
    h=np.zeros(rc.WIDTH)
    for text in utterances:
        h=rc.append(rails,h,text)
    return h


def contact(rails,utterances,twin,prefix):
    h=field(rails,utterances)
    other=field(rails,twin)
    u=rc.compare(rails,h,other,prefix)
    return dict(owner=u["sim"],opposite=u["exchanged"],misaligned=u["noise"],
                copy=u["sham"],owner_level=u["level"],length=u["chars"],limited=u["cap"],none=u["empty"])


def currents(q):
    x=np.asarray([[s[k] for k in prior.FIELDS] for s in q],dtype=np.float64)
    assert np.isfinite(x).all()
    y=lambda k:np.array([s[k] for s in q],dtype=np.float64)
    u=prior.signals(x,y("sim"))
    def extra(z):
        return np.concatenate([u,prior.signals(x,z)[:,7:]],axis=1)
    zero=np.zeros(len(q))
    assert np.array_equal(y("owner"),y("copy"))
    assert len(q)>0 and np.array_equal(extra(y("copy")),extra(y("owner")))
    return dict(writer=u,joint=extra(y("owner")),rotated=extra(y("misaligned")),
                peak=extra(x[:,2]),exchange=extra(y("opposite")),erase=extra(zero))


def learn(practice):
    assert len(practice)==336 and {r["panel"] for r in practice}=={"name","sentence"}
    x=currents(practice)
    delta=np.array([r["own"]-r["direct"] for r in practice])
    return {k:prior.fit(x[k],delta) for k in ARMS}


def outputs(q,w):
    x=currents(q)
    v={k:prior.predict(z,w[k] if k in ARMS else w["joint"]) for k,z in x.items()}
    assert all(np.isfinite(t).all() for t in v.values())
    return dict(v,always=np.ones(len(q)),never=-np.ones(len(q)))


def choice(row,value):
    flag=int(value>0.)
    k="own" if flag else "direct"
    hit=row[k]
    old=row["direct"]
    return dict(look=flag,level=float(value),correct=hit,direct=old,helped=hit*(1-old),lost=old*(1-hit),
                stale=row[k+"_stale"]*(1-row["direct_stale"]),
                imagined=row[k+"_imagined"]*(1-row["direct_imagined"]),
                charged=10*hit-flag,best=max(old,row["own"]),output=row[k+"_reply"])


def total(group):
    assert group
    z={k:sum(g[k] for g in group) for k in
          ("look","correct","direct","helped","lost","stale","imagined","charged","best")}
    assert z["direct"]+z["helped"]-z["lost"]==z["correct"]
    return dict(z,n=len(group))


def paired(group):
    both=lambda key:sum(int(q[0][key] and q[1][key]) for q in group)
    was=both("direct")
    now=both("correct")
    losses=sum(int(all(r["direct"] for r in q) and not all(r["correct"] for r in q)) for q in group)
    gains=now-was+losses
    use=int(sum(a["look"]*(1-b["look"]) for a,b in group))
    avoid=int(sum((1-a["look"])*b["look"] for a,b in group))
    s=total([r for g in group for r in g])
    return dict(n=len(group),before=was,both=now,bound=both("best"),losses=losses,repairs=gains,
                suggestion_only=use,edit_only=avoid,stale=s["stale"],imagined=s["imagined"],
                passed=int(now>=was+2 and not losses and max(s["stale"],s["imagined"])<=2))
