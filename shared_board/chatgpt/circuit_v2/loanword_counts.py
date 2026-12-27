"""LOANWORD. Independent checks on exposure, preservation, opposing histories and gains."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loanword_cases import STEPS,K,ARMS,FIT,SETS,PANELS,trial,probe,digest,pin
from loom_counts import buckets,rows
LEMMA=("adequate","address","oracle","written","contact","all_nine","flat","once","donor",
       "known","holder","place","rival")
COMPARE=(("broad","blend","wording"),("both","link","wording"),
         ("link","blend","target"),("both","broad","target"))


def total(fits,steps,runs,items):
    course=buckets(fits,"seed","arm")
    trace=buckets(steps,"seed","arm")
    source=buckets(runs,"seed","arm")
    answers=buckets(items,"seed","arm")
    earlier=buckets(rows("fits","pinstripe"),"seed")
    assert len(answers)==len(source)==len(runs)==15
    assert len(course)==len(fits)==len(trace)==9
    assert len({r["program"]for r in runs})==1
    assert len({f["code"]for f in fits})==1
    book=digest()
    summary=[]
    gates=[]
    offset=[]
    contrasts=[]
    for i in (1,2,3):
        base,=earlier[i,]
        keep,=source[i,"keep"]
        for arm in FIT:
            f,=course[i,arm]
            log=trace[i,arm]
            assert len(log)==STEPS and [t["step"]for t in log]==list(range(1,STEPS+1))
            assert pin(log)==f["trace"]and f["replay"]==10 and f["coeff"]==1650
            assert f["model"]==log[-1]["model"]==source[i,arm][0]["active"]
            assert f["start"]==keep["active"]
            assert f["taught"]==int(arm!="broad")
            assert f["practice"]==(base["practice"]if arm=="link"else course[i,"both"][0]["practice"])
            assert f["practice"]==source[i,arm][0]["lesson"]
            assert (f["live"],f["padded"])==(base["live"],base["padded"])
            assert all(0<=q["majority"]<=4*K and q["batch"]==K for q in log)
        assert course[i,"broad"][0]["practice"]!=course[i,"link"][0]["practice"]
        assert [x["sample"]for x in trace[i,"broad"]]==[x["sample"]for x in trace[i,"both"]]
        group={}
        checks={}
        for a in ARMS:
            run,=source[i,a]
            assert pin(answers[i,a])==run["items"]and run["deck"]==book
            assert all(run[k]==keep[k]for k in ("controller","source","deposit"))
            assert run["active"]==run["deposit"]if a=="keep"else run["active"]!=run["deposit"]
            block=buckets(answers[i,a],"dataset","panel")
            assert len(block)==len(SETS)*len(probe.ALL)
            for d in SETS:
                for p in probe.ALL:
                    x=block[d,p]
                    assert len(x)==48
                    for j,q in enumerate(x):
                        expected=trial(d,p,j)
                        assert q["target"]==pin(expected)and q["j"]==j
                        assert all(q[k]in (0,1)for k in LEMMA)
                        assert 0<=q["chain"]<=4
                        assert q["strength"]==550000 or q["adequate"]==int(q["strength"]>550000)
                        assert q["ideal"]==550000 or q["oracle"]==int(q["ideal"]>550000)
                        assert q["all_nine"]<=min(q["holder"],q["place"])
                    if d not in SETS[:4]and p!="wording":
                        assert [q["adequate"]for q in x]==[q["adequate"]for q in block["again",p]]
                    group[a,d,p]=x
                    all9=sum(q["all_nine"]for q in x)
                    fours=sum(all(q["all_nine"]for q in x[k:k+4])for k in range(0,48,4))
                    sums={k:sum(z[k]for z in x)for k in LEMMA}
                    summary.append(dict(seed=i,arm=a,dataset=d,panel=p,n=48,groups=fours,**sums))
                hits=[sum(q["adequate"]for q in group[a,d,p])for p in PANELS[:-1]]
                hits2=[sum(q["adequate"]for q in group[a,d,p])for p in ("unknown","replaced")]
                paired=sum(m["adequate"]==r["adequate"]==1 and t["adequate"]==u["adequate"]==0
                       for m,u,t,r in zip(*(group[a,d,p]for p in ("meaning","unknown","replaced","reassigned")),strict=True))
                ok=min(hits)>=44 and max(hits2)<=2 and paired>=36
                checks[a,d]=dict(seed=i,arm=a,dataset=d,minimum=min(hits),unknown=hits2[0],changed=hits2[1],
                    fours=paired,support=int(ok))
                offset.append(checks[a,d])
        def n(a,d,p):return sum(x["all_nine"]for x in group[a,d,p])
        for a in ARMS:
            fresh=[n(a,d,"wording")for d in SETS]
            gain=sum(v-n("blend",d,"wording")for v,d in zip(fresh,SETS))
            old=[n(a,d,p)for d in SETS for p in ("ordinary","meaning","distance")]
            changes=[n(a,d,p)-n("keep",d,p)for d in SETS for p in ("ordinary","meaning","distance")]
            supported=sum(checks[a,d]["support"]for d in SETS)
            guards=min(old)>=36 and min(changes)>=-2
            threshold=min(fresh)>=32 and gain>=8*len(fresh)and guards
            allowed=threshold and supported==len(SETS)
            gates.append(dict(seed=i,arm=a,total=sum(fresh),low=min(fresh),delta=gain,old=min(old),worst=min(changes),
                 support=supported,retention=int(guards),usage=int(threshold),passed=int(allowed)))
        for a,b,kind in COMPARE:
            for d in SETS:
                x=group[a,d,"wording"]
                y=group[b,d,"wording"]
                assert all(s["target"]==t["target"]for s,t in zip(x,y,strict=True))
                delta=n(a,d,"wording")-n(b,d,"wording")
                up=sum(s["all_nine"]>t["all_nine"]for s,t in zip(x,y,strict=True))
                contrasts.append(dict(seed=i,arm=a,baseline=b,factor=kind,dataset=d,gain=delta,repair=up,spoil=up-delta))
    effects=[]
    for (i,k),g in buckets(contrasts,"seed","factor").items():
        rates=[sum(v["gain"]for v in e)for e in buckets(g,"arm").values()]
        new=min(z["gain"]for z in g if z["dataset"]in SETS[-2:])
        assert len(rates)==2
        effects.append(dict(seed=i,factor=k,low=min(rates),high=max(rates),new=new,
             favourable=int(min(rates)>=4*len(SETS)and new>=0)))
    return dict(summary=summary,support=offset,change=contrasts,gates=gates,effects=effects)


def verify():
    t=total(*(list(rows(k,"loanword"))for k in ("fits","steps","runs","items")))
    for key,v in t.items():assert v==list(rows(key,"loanword")),key
    for r in t["gates"]:print("LOANWORD",*r.values())


if __name__=="__main__":verify()
