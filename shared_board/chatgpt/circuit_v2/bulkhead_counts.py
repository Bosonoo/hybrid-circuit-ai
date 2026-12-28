"""BULKHEAD. Reproduce the four controls and count paired interference and switch losses."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sailloft_counts as old
from sailloft_counts import rows,buckets,change,PRIMARY

from bulkhead_cases import PRIOR,MODES,ARMS


def alignment(k,now,seeds):
    def key(v):
        return tuple(v[c]for c in ("seed","mode","panel","part","depth","j")if c in v)
    saved=[v for v in rows(k,"rigging")if v["seed"]in seeds and v["mode"]in PRIOR]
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
    original={r["seed"]:r for r in rows("runs","rigging")}
    seeds=[r["seed"]for r in runs]
    for r in runs:
        assert r["prior"]==original[r["seed"]]["exam"]
    for k,now in dict(paths=paths,switches=switches,**data).items():
        alignment(k,now,seeds)
    sights=buckets(paths,"seed","mode")
    queries=buckets(switches,"seed","mode")
    paired=[]
    for i in seeds:
        for ref in ("joint","only","ratio"):
            for m in MODES:
                if m!=ref:
                    paired.append(contrast(i,m,ref,sights,queries))
    decisions=[]
    for i in seeds:
        gates={r["mode"]:r for r in data["gates"]if r["seed"]==i}
        def earlier(m):
            x=[r for r in data["panels"]if r["seed"]==i and r["mode"]==m]
            assert len(x)==len(old.SCENES)
            return sum(r["internal_loss"]+r["later_loss"]for r in x)
        counts={m:earlier(m)for m in MODES}
        for m in MODES:
            u=gates[m]
            net=counts["ratio"]-counts[m]
            score=net>=8 and u["path"]
            primary=u["whole"]-gates["words"]["whole"]
            groups=u["groups"]-gates["words"]["groups"]
            better=(primary>=12 or groups>=4)and min(primary,groups)>=-2
            chosen=better and u["passed"]and score
            decisions.append(dict(seed=i,mode=m,earlier=counts[m],reduction=net,
                     vs_ratio=int(score),full=int(score and u["passed"]),
                     primary=primary,groups=groups,over_words=int(chosen)))
    return dict(**data,paired=paired,criteria=decisions)


def verify():
    r=total(*(list(rows(k,"bulkhead"))for k in ("runs","paths","switches")))
    for k,data in r.items():
        assert data==list(rows(k,"bulkhead")),k
    trained=list(rows("fits","bulkhead"))
    raw=buckets(list(rows("steps","bulkhead")),"seed","arm")
    models={v["seed"]:v["gates"]for v in rows("runs","bulkhead")}
    assert len(trained)==len(ARMS)*len(models)==len(raw)
    for x in trained:
        v=raw[x["seed"],x["arm"]]
        assert len(v)==384 and v[-1]["model"]==x["final"]and x["gates"]==models[x["seed"]]
        assert [u["j"]for u in v]==list(range(1,385))and x["replay"]==10
        assert sum(u["right"]for u in v[-64:])==x["right"]
    for v in r["gates"]:print("BULKHEAD",*v.values())
    for v in r["criteria"]:
        if v["mode"]in ARMS:print("BULKHEAD criteria",*v.values())


if __name__=="__main__":verify()
