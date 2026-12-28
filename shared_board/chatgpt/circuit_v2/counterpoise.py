"""COUNTERPOISE. Preserve four-way outcomes. Can a scalar offset even rank the twins?"""
from pathlib import Path
from collections import Counter
from statistics import median_low
import random,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cueframe_counts import AXES,STYLES,CROSS,pin,rows,buckets,one

COURSES=("cueframe","prompter","truss")


def trial(r):
    v=[[r[k+"_"+q]for q in ("decision","gap","lead")]for k in AXES]
    score=one(v)
    a,b,c,d=(t[2]for t in v)
    first,last=c-d,a-b
    lo,hi=max(b,d),min(a,c)
    return dict(first=first,last=last,both=int(min(first,last)>0),
                first_only=int(first>0>last),last_only=int(last>0>first),
                backwards=int(max(first,last)<0),ties=int(not first or not last),
                small=int(min(abs(first),abs(last))<=1),lo=lo,hi=hi,
                eligible=int(lo<hi),zero=int(lo<=0<hi),
                specific=score["joint"],other=score["wrong_mode"])


def largest(items):
    # Accept ordinary when L > cut, quiet otherwise. Each interval is [lo,hi).
    events=Counter()
    for item in items:
        if item["eligible"]:
            events[item["lo"]]+=1
            events[item["hi"]]-=1
    best=live=0
    for x in sorted(events):
        live+=events[x]
        best=max(best,live)
    assert not live
    return best


def profile(v):
    keys="specific other first_only last_only both backwards ties small eligible zero".split()
    o={k:sum(x[k]for x in v)for k in keys}
    assert o["both"]+o["first_only"]+o["last_only"]+o["backwards"]+o["ties"]==len(v)
    o.update(n=len(v),max_joint=largest(v))
    assert o["zero"]<=o["max_joint"]<=o["eligible"]<=o["both"]
    o.update(med_min=median_low(min(x["first"],x["last"])for x in v),
             med_sum=median_low(x["first"]+x["last"]for x in v),
             med_width=median_low(x["hi"]-x["lo"]for x in v))
    return o


def contrast(x,y):
    result={}
    for key in ("specific","eligible","both","backwards"):
        result[key+"_gain"]=sum(a[key]<b[key]for a,b in zip(x,y,strict=True))
        result[key+"_lost"]=sum(a[key]>b[key]for a,b in zip(x,y,strict=True))
        assert result[key+"_gain"]-result[key+"_lost"]==sum(r[key]for r in y)-sum(r[key]for r in x)
    return result


def samples(tag,records):
    i,scenario,arm=tag
    for family in (*STYLES,"all"):
        family_records=[r for r in records if family=="all"or r["family"]==family]
        options=["both"]
        if scenario in ("roles","held")and family!="all":options+=["one","two"]
        for where in options:
            subset=[x for x in family_records if where=="both"or
                    ("one","two")[(x["j"]//6)%2]==where]
            if scenario!="practice":
                assert len(subset)==(72 if family=="all"else 24 if where=="both"else 12)
            ids=pin([(x["family"],x["j"],x["messages"],x["stream"],x["bag"])for x in subset])
            yield (i,scenario,arm,family,where),ids,[trial(r)for r in subset]


def tables():
    scores=[];compared=[];inputs=[]
    prior={}
    for origin in COURSES:
        cells,detail,stamp=("cells","summary","records")if origin=="cueframe"else("commands","stages","commands")
        runs=list(rows("runs",origin))
        if not runs:continue
        lookup={(x["seed"],x["scenario"],x["arm"],x["family"]):x for x in rows(detail,origin)}
        cases=buckets(rows(cells,origin),"seed")
        assert set(cases)==set((x["seed"],)for x in runs)and len(runs)==len(cases)
        for run in runs:
            i=run["seed"]
            data=cases[i,]
            assert run[stamp]==pin(data)
            inputs.append(dict(course=origin,seed=i,n=len(data),key=run[stamp],exam=run["exam"]))
            for tag,subset in buckets(data,"seed","scenario","arm").items():
                for key,ids,batch in samples(tag,subset):
                    n,g,m,f,b=key
                    name=dict(course=origin,seed=n,scenario=g,arm=m,family=f,intro=b)
                    value=profile(batch)
                    if b=="both":
                        ref=lookup[n,g,m,f]
                        assert ref["n"]==len(batch)and ref["joint"]==value["specific"]
                        assert ref["wrong_mode"]==value["other"]
                    scores.append(dict(**name,**value))
                    if origin=="prompter":
                        prior[key]=(ids,batch)
                    if origin=="truss":
                        old="original"if m=="global"else m
                        earlier,first=prior[n,g,old,f,b]
                        assert earlier==ids
                        if m in ("original","direct"):assert batch==first
                        compared.append(dict(**name,earlier=old,n=len(batch),**contrast(first,batch)))
    assert scores
    return dict(inputs=inputs,summary=scores,pairs=compared)


def test():
    rnd=random.Random(9017)
    for n in range(1,81):
        items=[]
        for _ in range(n):
            leads=[rnd.randint(-30,30)for _ in range(4)]
            r={ax+"_"+k:v for ax,l in zip(AXES,leads,strict=True)
                 for k,v in zip(("decision","gap","lead"),(int(l<=0),abs(l),l),strict=True)}
            items.append(trial(r))
        s=profile(items)
        assert s["max_joint"]==max(sum(x["lo"]<=p<x["hi"]for x in items)for p in range(-31,32))
        assert s["specific"]==s["zero"]
        assert not any(contrast(items,items).values())
    print("COUNTERPOISE exhaustive integer sweep, ties and self contrast passed")


if __name__=="__main__":
    t=time.monotonic()
    assert not sys.flags.optimize and sys.argv[1:]in (["test"],["report"],["verify"])
    test()
    if sys.argv[1]!="test":
        data=tables()
        if sys.argv[1]=="report":
            from report import output
            for k,v in data.items():
                for j in range(0,len(v),768):output(f"counterpoise_{k}_{j//768+1:03d}.csv",v[j:j+768])
        for k,v in data.items():assert list(rows(k,"counterpoise"))==v,k
        for r in data["summary"]:
            if r["arm"]=="level"and r["scenario"]=="held"and r["intro"]=="both":
                print("COUNTERPOISE",*[r[k]for k in "course seed family specific both backwards ties eligible max_joint".split()])
    assert time.monotonic()-t<300
