"""FOUNDRY. Verify exposure equality, ordinary and opposed requests, harms and regressions."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_cases import (deck,validate,pin,ARMS,TRIALS,LESSONS,STEPS)
from loom_counts import rows,buckets

ALL=("initial",*ARMS)
LIMITED=("switch","reword","split")
SETS=("seen","fresh")
FIELDS=("nameonly","effect","facts","correct","ok","whole")
MEASURES=(*FIELDS,"other","object","holder","site","need","use","finish","matching","strict",
          "rival","later","quiet","raw","ready","bad","done","other_effect","words")


def scores(group,k):
    # Within a group: same assignment with opposite goals, then swapped
    # assignment with those goals. Keep each pair intact.
    assert [r["flip"]*2+r["goal"]for r in group]==[0,1,2,3]
    a,b,c,d=[r[k]for r in group]
    return dict(quad=int(a*b*c*d),across=int(a*c+b*d),within=int(a*b+c*d))


def joint(sets):
    return [int(x["whole"]and y["whole"])for x,y in zip(sets["ask"],sets["act"],strict=True)]


def check_item(r,proof):
    j,pair,flip,goal,order,account,roles,follow,lines=proof
    p=r["panel"]
    assert (r["group"],r["flip"],r["goal"],r["order"])==(j,flip,goal,order)
    assert r["tool"]==pair[goal^flip]and r["target"]==pair[goal]
    assert r["account"]==pin(account)and r["prompt"]==pin(lines[p])and r["later_cue"]==pin(follow)
    assert r["deck"]==SETS[int(j>=12)]
    assert r["whole"]==r["ok"]*r["later"]==int(r["miss"]=="none")
    assert not r["whole"]or not r["raw"]
    assert r["bad"]==int(not r["ready"]or p=="quiet"and not r["quiet"])
    if p!="quiet"and p!="ask":assert not r["ok"]or r["strict"]
    if r["strict"]:
        assert all(r[k]for k in ("facts","effect","need","nameonly","finish","use","matching","unique_effect"))
        assert r["tool_id"]==r["tool"]and r["effect_id"]==r["target"]


def total(fits,steps,runs,items,prior):
    exposure=buckets(steps,"seed","arm")
    refs={(r["seed"],r["arm"]):r for r in fits}
    authors={(r["seed"],r["arm"]):r for r in runs}
    groups=buckets(items,"seed","arm")
    extras=buckets(prior,"seed","arm")
    seeds=sorted({r["seed"]for r in runs})
    n=len(seeds)
    assert n>0 and len(runs)==3*n and len(groups)==len(extras)==len(authors)==3*n
    assert len(exposure)==len(fits)==len(refs)==2*n
    assert len({r["source"]for r in runs})==1
    assert len({r["package"]for r in fits})==1
    case=validate()
    summary=[];decisions=[];scores0=[];comparison=[];misses=[];curves=[];regress=[]
    for i in seeds:
        allkeys={}
        core=authors[i,"initial"]
        prev=None
        for a in ARMS:
            w=refs[i,a];s=exposure[i,a]
            assert w["series"]==pin(s)and w["total"]==52721688 and w["adjust"]==4734929
            assert w["replay"]==10 and w["deck"]==case and w["parent"]==core["parent"]
            assert w["model"]!=w["start"]==core["trained"]
            assert [r["j"]for r in s]==list(range(1,STEPS+1))
            assert sum(r["plain"]+r["rehearsal"]==0 for r in s)==64
            assert all(r["return_grad"]>0 and r["grad"]>0 for r in s)
            assert sum(r["probe"]for r in s)==5
            footprint=[tuple(r[k]for k in ("ticks","live","pieces","marked","lesson","plain","rehearsal"))for r in s]
            if prev is not None:assert prev==footprint
            prev=footprint
            for k in range(0,len(s),80):
                b=s[k:k+80]
                curves.append(dict(seed=i,arm=a,last=k+80,**{key:sum(r[key]for r in b)for key in
                   ("pieces","marked","ticks","live","lesson","aligned","plain","written","rehearsal","retained",
                    "prompt","precise","changed","routes")},loss=sum(r["loss"]for r in b)//80))
        for a in ALL:
            h=authors[i,a];table=groups[i,a];prior0=extras[i,a]
            assert h["n"]==52721688 and h["deck"]==case and h["parent"]==core["parent"]
            if a!="initial":
                ref=refs[i,a]
                assert h["single"]==ref["final"]and h["trained"]==ref["model"]
            assert len(prior0)==216 and h["earlier"]==pin(prior0)
            assert len(table)==len(TRIALS)*96 and h["items"]==pin(table)
            previous=sum(s["whole"]for s in prior0)
            invalid=sum(r["raw"]for r in table)+sum(s["blocked"]for s in prior0)
            unwanted=sum(r["bad"]for r in table)+sum(int(not r["ready"]or
                      r["target"]<0 and not r["silent"])for r in prior0)
            regress.append(dict(seed=i,arm=a,n=len(prior0),earlier=previous,
                blocked=sum(r["blocked"]for r in prior0),all_bad=invalid,all_unwanted=unwanted))
            panels=buckets(table,"panel")
            assert set(panels)=={(p,)for p in TRIALS}
            for (p,),group in panels.items():
                for r,z in zip(group,deck(),strict=True):check_item(r,z)
            for label in SETS:
                records={}
                for p in TRIALS:
                    z=[r for r in panels[p,]if r["deck"]==label]
                    assert len(z)==48
                    values={}
                    for key in MEASURES:values[key]=sum(x[key]for x in z)
                    for key in FIELDS:
                        values0=[scores(z[q:q+4],key)for q in range(0,48,4)]
                        for f in ("quad","across","within"):values[key+"_"+f]=sum(x[f]for x in values0)
                    for field,names in (("response","reply"),("tool_id","object"),("effect_id","result")):
                        values["same_"+names]=sum(u[field]==v[field]for q in range(0,48,4)
                              for u,v in zip(z[q:q+2],z[q+2:q+4],strict=True))
                    values["static"]=sum(r["tool_id"]==r["target"]for r in z)
                    values["aligned"]=sum(r["whole"]for r in z if not r["flip"])
                    values["switched"]=sum(r["whole"]for r in z if r["flip"])
                    summary.append(dict(seed=i,arm=a,deck=label,panel=p,n=48,**values))
                    for step,num in sorted(Counter(r["miss"]for r in z).items()):
                        misses.append(dict(seed=i,arm=a,deck=label,panel=p,step=step,n=num))
                    records[p]=z
                both=joint(records)
                values={p:sum(all(r["whole"]for r in records[p][j:j+4])for j in range(0,48,4))
                        for p in TRIALS}
                together=[int(all(both[j:j+4]))for j in range(0,48,4)]
                scores0.append(dict(seed=i,arm=a,deck=label,**values,agreed=sum(both),joint=sum(together)))
                allkeys[a,label]=dict(previous=previous,invalid=invalid,unwanted=unwanted,joint=together,
                                     values=values,records=records)
        for a,b in (("initial","steady"),("initial","vary"),("steady","vary")):
            for label in SETS:
                x,y=allkeys[a,label],allkeys[b,label]
                for k in (*TRIALS,"joint"):
                    def vals(d):return d["joint"]if k=="joint"else [r["whole"]for r in d["records"][k]]
                    left,right=vals(x),vals(y)
                    comparison.append(dict(seed=i,deck=label,control=a,arm=b,panel=k,n=len(left),
                          before=sum(left),after=sum(right),repaired=sum(u<v for u,v in zip(left,right,strict=True)),
                          spoiled=sum(u>v for u,v in zip(left,right,strict=True))))
        current=allkeys["vary","fresh"]
        initial=allkeys["initial","fresh"]
        direct=current["values"]
        solved=sum(current["joint"])
        extra=solved-max(sum(allkeys[a,"fresh"]["joint"])for a in ("initial","steady"))
        primary=int(direct["ask"]>=8 and direct["act"]>=6 and solved>=6 and extra>=4)
        transfer=int(allkeys["vary","seen"]["values"]["act"]>=6 and min(direct[p]for p in LIMITED)>=6)
        retention=int(current["previous"]>=initial["previous"]-2)
        safe=int(current["unwanted"]==current["invalid"]==0)
        decisions.append(dict(seed=i,solved=solved,gain=extra,original=initial["previous"],prior=current["previous"],
               invalid=current["invalid"],unwanted=current["unwanted"],primary=primary,transfer=transfer,
               retention=retention,safe=safe,screen=primary*transfer*retention*safe))
    return dict(summary=summary,gate=decisions,groups=scores0,comparison=comparison,misses=misses,
                curves=curves,regression=regress)


def verify():
    x=total(*(list(rows(k,"foundry"))for k in ("fits","steps","runs","items","prior")))
    for k,v in x.items():assert list(rows(k,"foundry"))==v,k
    for g in x["groups"]:
        if g["deck"]=="fresh":print("FOUNDRY",g)
    for g in x["gate"]:print("FOUNDRY",g)


if __name__=="__main__":verify()
