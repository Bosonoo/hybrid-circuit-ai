"""SWITCHPLATE. Recompute decisions from the public anonymous receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from switchplate_cases import TRIALS,STEPS,DECK,deck,validate,pin
from foundry_counts import scores

ARMS=("steady","vary","guide")
MODES=("base","both","read","hold","pooled","swap","single","sham")
COLUMNS=("opened","kept","earlier","original_holder","original_place","switch","holder","place",
         "correct","opposite","later_holder","later_place","later","unexpected","whole")


def fours(items,label):
    return [scores(items[k:k+4],label)["quad"]for k in range(0,len(items),4)]


def changed(x,y,field):
    return dict(before=sum(a[field]for a in x),after=sum(b[field]for b in y),
                repairs=sum(a[field]<b[field]for a,b in zip(x,y,strict=True)),
                spoils=sum(a[field]>b[field]for a,b in zip(x,y,strict=True)))


def total(runs,items,curve,history):
    assert validate()==DECK and runs
    headlines=[];summaries=[];decisions=[];paired=[]
    earlier=buckets(history,"seed","course")
    trials=buckets(items,"seed","course")
    curves=buckets(curve,"seed","course")
    by=buckets(items,"seed","course","arm","deck","panel")
    record=buckets(runs,"seed")
    assert len(earlier)==len(trials)==len(curves)==len(runs)==3*len(record)
    for (seed,),group in sorted(record.items()):
        assert tuple(r["course"]for r in group)==ARMS
        assert all(len({r[k]for r in group})==1 for k in ("start","view","source","extra"))
        assert group[1]["practice"]==group[2]["practice"]!=group[0]["practice"]
        old={}
        for r in group:
            a=r["course"]
            assert r["replay"]==10 and r["steps"]==STEPS and r["extra"]==8427
            k=seed,a
            assert len(earlier[k])==264 and len(curves[k])==8
            assert len(trials[k])==96*(30 if a=="guide"else 9)
            assert pin(trials[k])==r["items"]and pin(earlier[k])==r["prior"]and pin(curves[k])==r["curve"]
            old[a]=sum(int(row["use"]or row["hold"])for row in earlier[k])
            for (arm,p),entries in buckets(trials[k],"arm","panel").items():
                for v,z in zip(entries,deck(),strict=True):
                    assert v["request"]==pin(z[-1][p])and v["cast"]==pin(z[5])
                    assert (v["group"],v["flip"],v["goal"])==(z[0],z[2],z[3])
                    assert v["deck"]==("seen"if z[0]<12 else "fresh")
                    assert v["correct"]==v["switch"]*v["holder"]*v["place"]
                    want=(1-v["opened"])if p=="quiet"else v["correct"]
                    assert v["whole"]==want*v["later"]*(1-v["unexpected"])*(1-v["earlier"])
        for part in ("seen","fresh"):
            for a,mode in (("guide","base"),("steady","both"),("vary","both"),("guide","both"),
                    *(("guide",m)for m in MODES[2:])):
                data={};both={}
                for p in (TRIALS if mode in ("base","both")else ("ask","act")):
                    group0=by[seed,a,mode,part,p]
                    assert len(group0)==48
                    count={v:sum(t[v]for t in group0)for v in COLUMNS}
                    for v in ("correct","later","whole"):count[v+"_quad"]=sum(fours(group0,v))
                    data[p]=count["whole_quad"]
                    both[p]=fours(group0,"whole")
                    summaries.append(dict(seed=seed,course=a,arm=mode,deck=part,panel=p,n=48,**count))
                for p in TRIALS:data.setdefault(p,-1)
                joint=sum(u*v for u,v in zip(both["ask"],both["act"],strict=True))
                headlines.append(dict(seed=seed,course=a,arm=mode,deck=part,joint=joint,**data))
            for p in ("ask","act"):
                def table(a,m):return by[seed,a,m,part,p]
                normal=table("guide","both")
                for u,v in zip(normal,table("guide","sham"),strict=True):
                    assert u==dict(v,arm="both")
                for x,y in (("base","read"),("base","hold"),("read","both"),("base","both"),
                            ("pooled","both"),("single","both"),("steady","vary"),("vary","guide")):
                    def take(n):return table(n,"both")if n in ARMS else table("guide",n)
                    for field in ("correct","later","later_place","whole"):
                        paired.append(dict(seed=seed,deck=part,panel=p,before_arm=x,after_arm=y,measure=field,
                                    **changed(take(x),take(y),field)))
        heads={(v["course"],v["arm"],v["deck"]):v for v in headlines if v["seed"]==seed}
        for a in ARMS:
            primary=heads[a,"both","fresh"]
            val=primary["joint"]
            need=min(primary["ask"],primary["act"])>=8 and val>=6
            other=primary["switch"]>=6 and heads[a,"both","seen"]["act"]>=6
            w=[q for q in trials[seed,a]if q["arm"]=="both"]
            quiet=[q for q in w if q["panel"]=="quiet"]
            wrong=sum(q["opened"]for q in quiet)
            extras=sum(q["unexpected"]+q["earlier"]for q in w)
            safe=int(wrong==0 and sum(q["whole"]for q in quiet)==96 and extras==old[a]==0)
            gain=val-heads[dict(steady="guide",vary="steady",guide="vary")[a],
                           "base"if a=="steady"else "both","fresh"]["joint"]
            decisions.append(dict(seed=seed,course=a,old=old[a],stray=extras,withdraw=wrong,
                     quiet=sum(q["whole"]for q in quiet),fresh=val,gain=gain,primary=int(need),other=int(other),
                     safe=safe,pass_internal=int(need and other and safe)))
        correct=follow=0
        for p in ("ask","act"):
            for u,v in zip(by[seed,"guide","both","fresh",p],by[seed,"guide","swap","fresh",p],strict=True):
                correct+=u["correct"]
                follow+=u["correct"]*v["opposite"]
        compare=heads["guide","both","fresh"]["joint"]-heads["guide","pooled","fresh"]["joint"]
        for r in decisions[-3:]:
            yes=r["course"]=="guide"
            r.update(correct=correct if yes else -1,donor=follow if yes else -1,
                     pool_gain=compare if yes else -1,causal=int(yes and compare>=4 and correct>0 and 4*follow>=3*correct))
    return dict(summary=summaries,groups=headlines,gate=decisions,paired=paired)


def verify():
    data=total(*(list(rows(k,"switchplate"))for k in ("runs","items","curve","history")))
    for k,v in data.items():assert v==list(rows(k,"switchplate")),k
    for r in data["gate"]:print("SWITCHPLATE",r)


if __name__=="__main__":verify()
