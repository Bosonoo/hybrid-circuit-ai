"""HALYARD. Numerical endpoint, component and complementary effect checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from brocade_cases import pin
from loom_counts import rows,buckets
NAMES=("layers","rivet","rolling","request","pen")
PART={**{a:1<<k for k,a in enumerate(NAMES)},"banks":6}
CROSS={"remote":0,"writer":31,**PART,**{"omit_"+a:31^m for a,m in PART.items()}}
FIELDS=("facts","need","use","effect","finish","strict","later","whole","note","five",
        "continued","raw_end","via_end","other_short","empty","internal","ready","bad","raw")


def comparisons(runs,items):
    groups=buckets(items,"seed","panel","arm")
    older={(v["seed"],v["panel"],v["arm"],v["j"]):v for v in rows("items","hawser")}
    assert len(groups)==2*len(CROSS)*len(runs)>0
    totals=[];pairs=[];effect=[];observed=[]
    for r in runs:
        i=r["seed"]
        assert r["items"]==pin([v for v in items if v["seed"]==i])
        for p in ("four","scatter"):
            tag=dict(seed=i,panel=p)
            bag={a:groups[i,p,a]for a in CROSS}
            for name,w in zip(NAMES,(15360,6145,6176,418,258),strict=True):
                v=[x[name]for x in bag["remote"]]
                assert len(v)==48 and min(v)>=0 and max(v)<=w
                observed.append(dict(**tag,source=name,width=w,n=len(v),changed=sum(u>0 for u in v),
                                     total=sum(v),largest=max(v)))
            summary={}
            for a,z in bag.items():
                assert [u["j"]for u in z]==list(range(48,96))
                for v in z:
                    j=v["j"]
                    source=older[i,p,"remote",j]
                    assert v["mask"]==CROSS[a]
                    assert v["lexical"]==source["received"]
                    assert all(v[k]==source[k]for k in ("prompt","account","internal","ready","same"))
                    other=bag["remote"][j-48]
                    assert all(v[k]==other[k]for k in (*NAMES,"hidden"))
                    if a in ("writer","remote"):
                        endpoint=older[i,p,a,j]
                        assert all(v[k]==endpoint[k]for k in ("response","attempt","post","state","need","effect"))
                    if v["same"]:
                        assert sum(v[k]for k in NAMES)==0
                    for end in ("remote","writer"):
                        if all(not v[k]or (CROSS[end]&flag)==(CROSS[a]&flag)for k,flag in list(PART.items())[:5]):
                            assert all(v[k]==bag[end][j-48][k]for k in ("response","attempt","post"))
                score=dict(**tag,arm=a,n=len(z),**{k:sum(v[k]for v in z)for k in FIELDS},
                    quartets=sum(all(v["whole"]for v in z[j:j+4])for j in range(0,48,4)),
                    same=sum(v["same"]for v in z))
                totals.append(score);summary[a]=score
            for a in PART:
                omit="omit_"+a
                hit={}
                for b,c in (("remote",a),(omit,"writer")):
                    items0=list(zip(bag[b],bag[c],strict=True))
                    counts=dict(**tag,part=a,before=b,after=c,
                            same=sum(u["response"]==v["response"]for u,v in items0),
                            post=sum(u["post"]==v["post"]for u,v in items0),
                            before_equal=sum(u["received"]==v["received"]for u,v in items0))
                    for k in ("need","note","later","whole","bad","effect","raw"):
                        up=sum(u[k]<v[k]for u,v in items0)
                        down=sum(u[k]>v[k]for u,v in items0)
                        counts[k+"_up"]=up;counts[k+"_down"]=down
                    pairs.append(counts)
                    if b=="remote":hit=counts
                def difference(b,c,k):
                    return (summary[c][k]-summary[b][k])*(-1 if k=="note"else 1)
                stable=max(hit["whole_down"],hit["later_down"])<=2 and not hit["bad_up"]and not hit["raw_up"]
                for k in ("need","note"):
                    total=difference("remote","writer",k)
                    alone=difference("remote",a,k)
                    cost=difference(omit,"writer",k)
                    size=total>=8 and alone>=8 and 5*alone>=3*total and cost>=6
                    effect.append(dict(**tag,part=a,metric=k,total=total,alone=alone,cut=cost,
                           visits=hit["whole_down"],later=hit["later_down"],stable=int(stable),
                           carries=int(size and stable)))
    return dict(summary=totals,changes=pairs,contribution=effect,components=observed)


def verify():
    out=comparisons(list(rows("runs","halyard")),list(rows("items","halyard")))
    for k,v in out.items():assert v==list(rows(k,"halyard"))
    for v in out["contribution"]:
        if v["metric"]=="need":print("HALYARD",*v.values())


if __name__=="__main__":verify()
