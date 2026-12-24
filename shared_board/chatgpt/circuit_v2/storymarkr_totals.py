"""Keep predictions on earlier and new requests separate."""
from collections import defaultdict
from storymark_totals import intake,ARMS


def branches(t,i,a):
    earlier=[r for r in t["queries"] if(r["seed"],r["arm"])==(i,a)]
    for panel,rows in (("repeat",earlier),("extra",[r for r in t["fresh"] if(r["seed"],r["arm"])==(i,a)])):
        assert len(rows)==576
        for variant in ("prior","action","object","current"):
            temp=defaultdict(list)
            wrong=fix=breaks=improve=0
            by=defaultdict(list)
            for v in rows:
                opinion=dict(v)
                for channel in ("carry","short","dark","other"):
                    for k,parts in (("mode",("object","prior")),("object",("action","prior"))):
                        key=channel+"_"+k
                        if variant in parts:opinion[key]=v["prior_"+key]
                    m,obj=opinion[channel+"_mode"],opinion[channel+"_object"]
                    opinion[channel+"_response"]=0 if m==2 and obj==12 else m
                temp["queries"].append(opinion)
                if v["ask"]!=2:continue
                target=v["object"]
                old=int(v["prior_carry_mode"]==2 and v["prior_carry_object"]==target)
                ok=int(opinion["carry_mode"]==2 and opinion["carry_object"]==target)
                if v["prior_carry_object"]==12 and target!=12:
                    wrong+=1
                    improve+=ok
                fix+=int(not old and ok)
                breaks+=int(old and not ok)
                by[target].append((ok,opinion["carry_object"]==target,opinion["short_object"]==target))
            intake(temp,i,a)
            for k,out in (("screen","detail"),("intake","selection")):
                for r in temp[k]:t[out].append(dict(panel=panel,variant=variant,**r))
            t["factors"].append(dict(seed=i,arm=a,panel=panel,variant=variant,
                 refused=wrong,recover=improve,repair=fix,spoil=breaks))
            assert set(by)==set(range(13))
            for target,values in sorted(by.items()):
                t["subjects"].append(dict(seed=i,arm=a,panel=panel,variant=variant,subject=target,
                       n=len(values),matched=sum(z[0]for z in values),current=sum(z[1]for z in values),
                       crop=sum(z[2]for z in values)))
    old=[x for x in t["legacy"]if(x["seed"],x["arm"])==(i,a)]
    assert len(old)==120
    for g in ("repeat","further"):
        rows=[x for x in old if x["panel"]==g]
        assert len(rows)==60
        for route in ("before","after"):
            score=lambda x:int(x["task"]==x[route])
            easy=[x for x in rows if x["j"]<4 and x["turn"]==0]
            silent=[x for x in rows if x["task"]==0]
            t["requests"].append(dict(seed=i,arm=a,panel=g,route=route,total=len(rows),quiet=len(silent),
                   correct=sum(map(score,rows)),inactive=sum(map(score,silent)),job=sum(map(score,easy)),
                   write=sum(x[route]==1 for x in rows),draw=sum(x[route]==2 for x in rows)))


def compare(t,original):
    history={(q["seed"],q["arm"],q["case"]):q for q in original}
    for v in t["visits"]:
        key=(v["seed"],v["arm"],v["case"])
        if key not in history:continue
        former=history[key]
        for k in ("usable","requested","drawn","pair","pre","post","quiet","stop","whole"):
            t["paired"].append(dict(seed=key[0],arm=key[1],case=key[2],metric=k,before=former[k],after=v[k],
                     repair=int(v[k]>former[k]),spoil=int(v[k]<former[k])))
