"""VIGNETTE. Replay decisions from per-visit receipts. No fitted networks required."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import buckets,rows
from pivot_counts import strict
from vignette_cases import deck,pin,ARMS,PANELS,pb

SCORES=("chosen","problem","action","effect","facts","strict","whole","later","silent")
EXTRA=("ready","intrusion","truncated","blocked","foreign","empty","words","place","actor","object",
       "rejected","practice","act_copy","every")
KEYS=("chosen","problem","whole")


def pairs(block,k):
    assert len(block)==96
    return [int(x[k]and y[k])for x,y in zip(block[::2],block[1::2],strict=True)]


def row(i,a,name,trial):
    sums={k:sum(t[k]for t in trial)for k in (*SCORES,*EXTRA)}
    match=sum(x["story"]==y["story"]for x,y in zip(trial[::2],trial[1::2],strict=True))
    distinct=len({v["story"]for v in trial})
    group={k+"_pair":sum(pairs(trial,k))for k in SCORES}
    conditional={f"{k}_kept":sum(t[k]*t["chosen"]for t in trial)for k in ("problem","action","effect","whole")}
    assert sums["problem"]>=sums["action"]>=sums["effect"]
    return dict(seed=i,arm=a,panel=name,n=len(trial),**sums,**group,**conditional,same=match,unique=distinct)


def total(runs,items,prior):
    cases=deck()
    book=buckets(prior,"seed","arm")
    data=buckets(items,"seed","arm")
    ref={(r["seed"],r["arm"]):r for r in runs}
    previous=buckets(rows("items","intarsia"),"seed","arm")
    seeds=sorted({r["seed"]for r in runs})
    assert seeds and len(ref)==len(runs)==len(data)==4*len(seeds)and len(book)==3*len(seeds)
    assert len({v["scripts"]for v in runs})==1
    summary=[];change=[];earlier=[];gate=[];groups=[]
    for i in seeds:
        baseline=ref[i,"select"]
        panels={}
        for a in ARMS:
            r=ref[i,a]
            block=data[i,a]
            assert r["items"]==pin(block) and r["deck"]==pin(cases)
            assert all(r[k]==baseline[k]for k in ("start","body","prior","inputs","contact","paired"))
            assert (r["n"],r["width"])==((52721688,28357)if a=="select"else(52723247,28494))
            if a!="select":assert r["model"]==ref[i,"quick"]["model"]
            assert len(block)==480
            for t,(entry,side,name)in zip(block,((e,j,p)for e in cases for j in range(4)for p in PANELS),strict=True):
                idx,acc,_,_,_,allreq=entry
                line,_,_,ans,bad=allreq[name][side]
                assert (t["j"],t["case"],t["side"],t["panel"])==(idx,acc,side,name)
                assert t["cue"]==pin(line)and t["chosen"]==strict(t)
                assert (t["target"],t["rival"])==(ans,bad)and t["delta"]<=200
                assert t["rejected"]==int(bad>=0 and t["first_problem"]==bad)
            panel={p:[t for t in block if t["panel"]==p]for p in PANELS}
            panels[a]=panel
            for name,b in panel.items():
                summary.append(row(i,a,name,b))
                for k in range(0,96,4):
                    four=b[k:k+4]
                    ok={s:int(all(t[s]for t in four))for s in SCORES}
                    groups.append(dict(seed=i,arm=a,panel=name,j=four[0]["j"],**ok))
            checks=book.get((i,a),[])
            assert r["regression"]==pin(checks)and len(checks)==(0 if a=="donor"else 216)
            if a=="select":assert checks==previous[i,"select"]
            if checks:
                earlier.append(dict(seed=i,arm=a,n=len(checks),**{k:sum(q[k]for q in checks)
                 for k in ("whole","later","problem","effect","ready","blocked","strict")},
                 withdrawn=sum(q["silent"]for q in checks if q["target"]<0)))
        # Both the old and actual answer can change. Never condition the primary count on correctness.
        paircount=lambda a,p,s:sum(pairs(panels[a][p],s))
        for p in PANELS:
            q=panels["quick"][p]
            for j,t in enumerate(q):
                force=panels["full"][p][j]
                d=panels["donor"][p][j]
                assert force["trace"]==t["trace"]==d["trace"]
                twin=q[j if p=="quiet"else j^1]
                assert (twin["level0"],twin["level1"])==(d["level0"],d["level1"])
                if p=="quiet":assert all(t[k]==d[k]for k in t if k!="arm")
            for a in ("select","full","donor"):
                b=panels[a][p]
                dif=sum(t["story"]!=u["story"]for t,u in zip(b,q,strict=True))
                for key in KEYS:
                    for size in (1,2):
                        x,y=[pairs(v,key)if size==2 else [t[key]for t in v]for v in (b,q)]
                        repair=sum(v<u for v,u in zip(x,y,strict=True))
                        loss=sum(v>u for v,u in zip(x,y,strict=True))
                        assert sum(y)-sum(x)==repair-loss
                        change.append(dict(seed=i,reference=a,panel=p,metric=key,size=size,
                                   n=len(x),old=sum(x),new=sum(y),fixed=repair,spoiled=loss,
                                   different=dif,net=repair-loss))
        prior_ok=lambda a:sum(t["whole"]for t in book[i,a])
        first={a:paircount(a,"switch","problem")for a in ARMS}
        second=paircount("quick","switch","whole")
        main=int(first["quick"]>=max(24,first["full"]+6,first["select"]+6) and second>=12)
        transfer=int(first["quick"]-first["donor"]>=6)
        side_panels=("after","reserved","same")
        held=int(all(paircount("quick",p,"problem")>=max(24,paircount("select",p,"problem")-2,
                      paircount("full",p,"problem")-2) for p in side_panels))
        old=prior_ok("select")
        now=prior_ok("quick")
        safety=int(all(t["ready"]and not t["blocked"]and(t["panel"]!="quiet"or t["silent"])
                       for t in data[i,"quick"])and all(t["ready"]and not t["blocked"]and
                       (t["target"]>=0 or t["silent"])for t in book[i,"quick"]))
        gate.append(dict(seed=i,**first,whole=second,old=old,now=now,safety=safety,
             primary=main,transferred=transfer,held=held,passed=int(main and transfer and held and safety and now>=old-2)))
    return dict(summary=summary,change=change,earlier=earlier,gate=gate,groups=groups)


def verify():
    q=total(*(list(rows(p,"vignette"))for p in ("runs","items","prior")))
    for name,v in q.items():assert list(rows(name,"vignette"))==v,name
    for t in q["gate"]:print("VIGNETTE",t)
    return q


if __name__=="__main__":verify()
