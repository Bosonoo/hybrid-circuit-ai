"""RIGGING. Reproduce all three controls and count paired interference and switch losses."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sailloft_counts as old
from sailloft_counts import rows,buckets,change,PRIMARY

PRIOR=("current","only","joint")
MODES=(*PRIOR,"guard","post","hold","shield","ratio")


def alignment(k,now,seeds):
    def key(v):
        return tuple(v[c]for c in ("seed","mode","panel","part","depth","j")if c in v)
    saved=[v for v in rows(k,"sailloft")if v["seed"]in seeds and v["mode"]in PRIOR]
    actual=[v for v in now if v["mode"]in PRIOR]
    assert saved and len(saved)==len({key(v)for v in saved})
    assert sorted(saved,key=key)==sorted(actual,key=key),k


def contrast(i,m,ref,sights,queries):
    def path(mode):
        return [r["all"]for r in sights[i,mode]]
    def fields(mode,k):
        return [r[k]for r in queries[i,mode]if r["panel"]in PRIMARY]
    joint=path("joint");only=path("only")
    v=path(m);base=path(ref)
    assert len(v)==len(joint)==len(only)==len(base)==576
    gain,loss=change(v,base)
    lost=[a and not b for a,b in zip(only,joint,strict=True)]
    recovered=sum(u and v[j]for j,u in enumerate(lost))
    net=sum(v)-sum(joint)
    big=sum(lost)>=20
    meets=(recovered*2>=sum(lost)and net>=20)if big else net>=-2
    stats=dict(seed=i,mode=m,reference=ref,n=len(v),correct=sum(v),gain=gain,loss=loss,
               difference=gain-loss,lost=sum(lost),restored=recovered,net=net,large=int(big),
               criterion=int(meets))
    for k in ("internal","later","whole","bad","both"):
        u,w=fields(m,k),fields(ref,k)
        assert len(u)==len(w)==192
        a,b=change(u,w)
        stats.update({k:sum(u),k+"_gain":a,k+"_loss":b})
    return stats


def total(runs,paths,switches):
    with patch.object(old,"MODES",MODES):
        data=old.total(runs,paths,switches)
    original={r["seed"]:r for r in rows("runs","sailloft")}
    seeds=[r["seed"]for r in runs]
    for r in runs:
        assert r["prior"]==original[r["seed"]]["exam"]
    for k,now in dict(paths=paths,switches=switches,**data).items():
        alignment(k,now,seeds)
    sights=buckets(paths,"seed","mode")
    queries=buckets(switches,"seed","mode")
    paired=[]
    for i in seeds:
        for ref in ("joint","only"):
            for m in MODES:
                if m!=ref:
                    paired.append(contrast(i,m,ref,sights,queries))
    decisions=[]
    if sorted(seeds)==[1,2,3]:
        for name,omitted,insert in (("secondary","guard","post"),("protection","post","guard")):
            op=[r for r in paired if r["reference"]=="joint"and r["mode"]==omitted]
            adds=[r for r in paired if r["reference"]=="only"and r["mode"]==insert]
            assert len(op)==len(adds)==3 and sum(r["large"]for r in op)==2
            decisions.append(dict(component=name,omission=omitted,insertion=insert,
                 major=int(all(r["criterion"]for r in op)),
                 restored=sum(r["restored"]for r in op),new_losses=sum(r["loss"]for r in op),
                 insert_losses=sum(r["loss"]for r in adds),insert_gains=sum(r["gain"]for r in adds)))
    return dict(**data,paired=paired,diagnosis=decisions)


def verify():
    r=total(*(list(rows(k,"rigging"))for k in ("runs","paths","switches")))
    for k,data in r.items():
        if data:assert data==list(rows(k,"rigging")),k
    for v in r["gates"]:print("RIGGING",*v.values())
    for v in r["diagnosis"]:print("RIGGING omission",*v.values())


if __name__=="__main__":verify()
