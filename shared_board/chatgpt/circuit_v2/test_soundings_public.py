"""Rebuild SOUNDINGS statistics from per-history margins and ESTUARY actions."""
from collections import defaultdict
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

METRICS="fast slow carried new residual margin uptake incoming".split()


def summarize(t):
    data=defaultdict(dict)
    for q in t["items"]:
        k=(q["seed"],q["model"],q["branch"],q["depth"])
        key=q["rule"],q["j"]
        assert key not in data[k]
        data[k][key]=q
        assert q["positive"] in (0,1) and (abs(q["margin"])<=1 or q["positive"]==(q["margin"]>0))
        assert q["carried"]==q["fast"]+q["slow"]
        assert abs(q["margin"]-q["carried"]-q["new"]-q["residual"])<=3
        assert 0<=q["uptake"]<=1000000 and q["eligible"]in (0,1)
        assert 0<=q["fail"]<=q["depth"]+1 and 0<=q["recover"]<=q["depth"]
        if q["recover"]:assert q["fail"]<q["recover"]
        if q["rule"]=="base":assert q["slow"]==0
    check={(z["seed"],z["model"])for z in t["runs"]}
    assert len(data)==len(check)*8
    summary={}
    for key,rows in sorted(data.items()):
        i,a,b,k=key
        assert (i,a)in check and b in ("retain","revise")and k in (0,4,8,16)
        assert len(rows)==512
        P=("base","chain")
        pairs=range(0,256,2)
        both=[j for j in pairs if all(rows[w,j+d]["eligible"]for w in P for d in (0,1))]
        assert both
        tag=dict(seed=i,model=a,branch=b,depth=k)
        for w in P:
            r=lambda j:rows[w,j]
            valid=[r(j+d)for j in both for d in (0,1)]
            def total(fn):return sum(all(fn(r(j+d))for d in (0,1))for j in both)
            hits=sum(all(r(j+d)["hit"]for d in (0,1))for j in pairs)
            initial=data[i,a,b,0]
            original=[all(initial[w,j+d]["hit"]for d in (0,1))for j in pairs]
            bothfail=sum(not original[j//2] and not all(r(j+d)["hit"]for d in (0,1))for j in pairs)
            entry=dict(**tag,rule=w,groups=128,ok=hits,joint=len(both),matched=total(lambda z:z["hit"]),
                      bothfail=bothfail,early=128-sum(original),later=128-hits,
                      above=total(lambda z:z["positive"]),kept=total(lambda z:z["carried"]>0),
                      failed=sum(z["fail"]<=k for z in valid),recovered=sum(z["recover"]>0 for z in valid),
                      clipped=sum(z["clip"]for z in valid),marks=sum(z["marked"]for z in valid))
            for f in METRICS:entry[f]=round(sum(x[f]for x in valid)/len(valid))
            t["summary"].append(entry)
            summary[key+(w,)]=entry
        t["change"].append(dict(**tag,**{f:summary[key+("chain",)][f]-summary[key+("base",)][f]
                   for f in ("ok","matched","above","kept",*METRICS)}))


def check():
    assert not sys.flags.optimize
    get=lambda key:list(table("soundings",key))
    t=defaultdict(list)
    t["runs"]=get("runs")
    t["items"]=get("items")
    for z in t["runs"]:
        assert z["model"]in ("signed","gru")and z["seed"]in (1,2,3)
        assert float(z["worst"])<1.e-5 and z["events"]==64
        for k in ("proof","exam","replay","code","owner","source"):
            assert re.fullmatch("[a-f0-9]{64}",z[k])
    assert len(t["items"])==4096*len(t["runs"])
    raw={(z["seed"],z["model"],z["rule"],z["trial"],z["j"]):z for z in table("estuary","items")
         if z["rule"]in ("base","chain")}
    for z in t["items"]:
        q=raw[z["seed"],z["model"],z["rule"],z["branch"]+"_"+str(z["depth"]),z["j"]//2]
        j=z["j"]%2
        assert z["eligible"]==(q["started"]>>j)&1
        assert z["hit"]==int(z["eligible"] and (q["actions"]>>(j*2))&3==3)
    summarize(t)
    assert t["summary"]==get("summary") and t["change"]==get("change")
    print("SOUNDINGS",len(t["runs"]),len(t["items"]),[x["carried"]for x in t["change"]
         if x["branch"]=="retain"and x["depth"]==16])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
