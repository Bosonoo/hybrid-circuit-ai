"""AMMETER recount. Model-free. Match ordinary complete answers before scoring margins."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ammeter_math as m
import barter_counts as c
from barter_counts import buckets,rows,pin,exam

STUDY="ammeter"
RAW=("jobs","readings","geometry")
TAG=("seed","arm")


def verify_score(tag,z,base):
    want,opp=z["desired"],z["opposing"]
    assert want!=opp and base["stamp"]==z["answer"]and base["initial"]==z["first"]
    assert z["start"]==int(want==z["first"])
    for k,source in zip(m.SCORES,("base","proposal")):
        lead=z[k+"_lead"]
        for name,outcome in (("preferred",lead>0),("tie",lead==0),("won",base[source]==want),
                             ("opposite",base[source]==opp)):
            assert z[k+"_"+name]==int(outcome),(tag,k,name)
        assert z[k+"_loss"]>=max(0,-lead)
        if z[k+"_won"]:assert z[k+"_loss"]==0
        if z[k+"_opposite"]:assert z[k+"_loss"]==-lead
        assert z[k+"_third"]==int(z[k+"_loss"]>max(0,-lead))


def group(tag,rec,s,voice):
    assert [(a["rev"],a["person"])for a in rec]==list(m.PAIR) and all(a["voice"]==voice for a in rec)
    assert rec[0]["desired"]==rec[3]["desired"]==rec[1]["opposing"]==rec[2]["opposing"]
    assert rec[0]["opposing"]==rec[3]["opposing"]==rec[1]["desired"]==rec[2]["desired"]
    totals={k:sum(a[s+"_"+k] for a in rec)for k in ("preferred","tie","third","won","opposite","lead")}
    return dict(**tag,signal=s,voice=voice,n=4,**totals,all_four=int(totals["preferred"]==4),
                first=sum(a["start"]for a in rec),exact=sum(a["ok"]for a in rec),
                complete=int(all(a["ok"]for a in rec)),signed=int(totals["lead"]>0),
                switch=sum(a["first"]!=b["first"]for a,b in zip(rec[:2],rec[2:],strict=True)))


def summarize(tag,v):
    assert len(v)==48
    tw=list(zip(v[::2],v[1::2],strict=True))
    assert all(a["voice"]==0 and b["voice"]==1 and (a["j"],a["first_order"])==(b["j"],b["first_order"]) for a,b in tw)
    totals={k:sum(x[k]for x in v)for k in ("n","preferred","tie","third","won","opposite","all_four",
                                            "first","exact","complete","switch","signed")}
    return dict(**tag,**totals,twice=sum(x["signed"]and y["signed"]for x,y in tw),
                reversed=sum(x["lead"]<0 and y["lead"]<0 for x,y in tw),
                split=sum(x["lead"]*y["lead"]<0 for x,y in tw),
                zero=sum(x["lead"]*y["lead"]==0 for x,y in tw),
                perfect=sum(x["all_four"]and y["all_four"]for x,y in tw))


def compare(tag,fromarm,x,y):
    assert len(x)==len(y)==48
    z=list(zip(x,y,strict=True))
    assert all(all(p[k]==q[k]for k in ("j","first_order","voice","signal","panel","seed"))for p,q in z)
    values={}
    for k in ("signed","all_four","complete"):
        values[k+"_gain"]=sum(b[k]>a[k]for a,b in z)
        values[k+"_loss"]=sum(a[k]>b[k]for a,b in z)
    return dict(**tag,baseline=fromarm,n=48,**values)


def aggregate(jobs,readings,geometry):
    runs,answers,patterns=(buckets(x,*TAG)for x in (jobs,readings,geometry))
    originals=buckets(rows("origin","barter"),*TAG)
    prior=buckets(rows("items","barter"),*TAG,*c.KEYS,"kind")
    assert runs and set(runs)==set(answers)==set(patterns)
    out={k:[]for k in ("quartets","summary","shapes","changes","leads")}
    signed={}
    summary={}
    for key,rs in runs.items():
        (model,)=rs
        (ref,)=originals[key]
        i,a=key
        assert model["source"]==ref["source"]and model["model"]==ref["author"]and model["replay"]==ref["exam"]
        assert model["exam"]==model["repeat"] and pin(answers[key])==model["readings"] and pin(patterns[key])==model["geometry"]
        assert len(answers[key])==384 and len(patterns[key])==240
        groups=buckets(answers[key],"panel","j","first_order")
        shapes=buckets(patterns[key],"panel","j","first_order")
        assert set(groups)==set(shapes)and len(groups)==48
        for panel in exam.NAMESPACES:
            origin=dict(seed=i,arm=a,panel=panel)
            for j,f in [(j,f)for j in range(12)for f in (0,1)]:
                groupid=panel,j,f
                items=groups[groupid]
                tag=dict(**origin,j=j,first_order=f)
                assert len(items)==8
                for v,r in m.PAIR:
                    u=exam.world(*groupid,v,r)
                    for w in (0,1):
                        q=items[4*v+2*r+w]
                        assert (q["voice"],q["rev"],q["person"])==(v,r,w)
                        (base,)=prior[(*key,*exam.key(u),("left","right")[w])]
                        assert q["case"]==pin(u)and q["ok"]==base["ok"]
                        verify_score(tag,q,base)
                for s in m.SCORES:
                    for v in (0,1):
                        out["quartets"].append(group(tag,items[4*v:4*v+4],s,v))
                assert [r["site"]for r in shapes[groupid]]==list(m.SITES)
                for r in shapes[groupid]:
                    assert -m.SCALE<=r["cosine"]<=m.SCALE and r["available"] in (0,1)
                    assert all(0<=r[k]<=m.SCALE for k in ("share0","share1"))
                    assert r["available"] or r["cosine"]==0
            for s in m.SCORES:
                tag=dict(**origin,signal=s)
                entries=[q for q in out["quartets"] if all(q[k]==v for k,v in tag.items())]
                signed[i,a,panel,s]=entries
                summary[i,a,panel,s]=summarize(tag,entries)
                out["summary"].append(summary[i,a,panel,s])
            for site in m.SITES:
                data=[q for q in patterns[key]if q["site"]==site and q["panel"]==panel]
                assert len(data)==24
                out["shapes"].append(dict(**origin,site=site,n=len(data),
                    absent=sum(not q["available"]for q in data),aligned=sum(q["cosine"]>0 for q in data),
                    against=sum(q["cosine"]<0 for q in data),
                    cosine=round(sum(q["cosine"]for q in data)/len(data)),
                    **{k:round(sum(q[k+"0"]+q[k+"1"]for q in data)/48)for k in ("transfer","asked","joint","share")}))
    for (i,a,p,s),data in signed.items():
        for b in ("balanced","fork","random","aux"):
            if b!=a and (i,b,p,s)in signed:
                out["changes"].append(compare(dict(seed=i,arm=a,panel=p,signal=s),b,signed[i,b,p,s],data))
        if p=="recast":
            n=summary[i,a,p,s]["twice"]
            old=summary[i,a,"familiar",s]["twice"]
            fork=summary.get((i,"fork",p,s),{}).get("twice",-1)
            out["leads"].append(dict(seed=i,arm=a,signal=s,familiar=old,recast=n,fork=fork,
                observed=int(n>=18 and old>=12),specific=int(a=="swap"and fork!=-1 and n>=18 and old>=12 and n>=fork+6)))
    return out


def verify():
    c.verify()
    evidence=aggregate(**{k:list(rows(k,STUDY))for k in RAW})
    for k,v in evidence.items():assert list(rows(k,STUDY))==v
    for q in evidence["summary"]:
        print("AMMETER",*[q[k]for k in ("seed","arm","panel","signal","preferred","won","third",
                                        "all_four","twice","split","exact","complete")])


if __name__=="__main__":verify()
