"""BALLOTBOX/R. Matched changes on each repeated word set. Public tables only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from report import output

ARMS=("end","mean","focus","guide")


def collect(name):
    table=[r for r in rows("items",name)if r["panel"].startswith("cross")and r["arm"]in ARMS]
    grouped=buckets(table,"seed","arm")
    by={}
    for (i,a),items in grouped.items():
        assert len(items)==1152
        for r in items:
            key=i,a,int(r["panel"][-3]),int(r["panel"][-2]),r["j"]
            target=by.setdefault(key,{})
            k=int(r["panel"][-1])
            assert k not in target
            target[k]=r
    for g in by.values():
        assert sorted(g)==[0,1,2,3]and [g[j]["role"]for j in (0,1)]==[g[j]["role"]for j in (3,2)]
    return by


def score(case):
    return [case[0]["high"]*case[1]["high"],case[2]["high"]*case[3]["high"]]


def assess():
    x,y=(collect(k)for k in ("ballotbox","ballotboxr"))
    a,b=(buckets(rows("runs",k),"seed","arm")for k in ("ballotbox","ballotboxr"))
    old,new=(buckets(rows("crosses",k),"seed","arm","novel","test")for k in ("ballotbox","ballotboxr"))
    gates=buckets(rows("gate","ballotboxr"),"seed","arm")
    results=[]
    for (i,t),run in b.items():
        if t=="before":continue
        assert t in ARMS and len(run)==len(a[i,t])==1
        for k in ("source","frozen","test","deck","order","first","adjust"):
            assert a[i,t][0][k]==run[0][k]
        for k in ("course","features","spans"):assert a[i,t][0][k]!=run[0][k]
        group=[]
        for n in (0,1):
            for panel in range(3):
                pairs=[]
                for j in range(48):
                    key=i,t,n,panel,j
                    for m in range(4):
                        for k in ("source","role"):assert x[key][m][k]==y[key][m][k]
                    pairs.append((*score(x[key]),*score(y[key])))
                before=sum(p*q for p,q,_,_ in pairs)
                after=sum(r*s for _,_,r,s in pairs)
                repairs=sum(p*q<r*s for p,q,r,s in pairs)
                spoils=sum(p*q>r*s for p,q,r,s in pairs)
                first,second,forward,reverse=[sum(v)for v in zip(*pairs,strict=True)]
                assert after==before+repairs-spoils
                assert before==old[i,t,n,panel][0]["high"]and after==new[i,t,n,panel][0]["high"]
                group.append(dict(seed=i,arm=t,novel=n,test=panel,first=first,second=second,forward=forward,
                            reverse=reverse,before=before,after=after,repairs=repairs,spoils=spoils,gain=after-before))
        receipt=gates[i,t][0]
        minimum=min(v["gain"]for v in group)
        passes=int(receipt["transfer"]and minimum>=12)
        for d in group:results.append(dict(**d,minimum=minimum,passes=passes))
        print(i,t,*[sum(r[k]for r in group)for k in ("first","second","forward","reverse","before","after","repairs","spoils")],minimum,passes)
    assert len(results)==72
    return results


if __name__=="__main__":
    assert not sys.flags.optimize and sys.flags.isolated
    out=assess()
    if sys.argv[1:]==["save"]:output("ballotboxr_order_001.csv",out)
    assert out==list(rows("order","ballotboxr"))
