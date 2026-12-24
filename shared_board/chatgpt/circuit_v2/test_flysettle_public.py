"""FLYSETTLE. Verify all contacts, paired outcomes and decisions independent of torch."""
from collections import defaultdict
import re,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flyswap_public import answer
from test_flyfold_public import MEASURES

ARMS=("slots","local","tied","hybrid")
METHODS=("original","match","own","mean")
N={"transfer":3,"blank":3,"six":6,"long":24,"new24":24,"new48":48,"rest":48,"slow":48}


def panels(t):
    events=defaultdict(list)
    for row in t["events"]:
        n=row["panel"]
        assert n in N and row["j"]==len(events[n])
        a,b=([int(j)for j in row[k][1:].split("_")]for k in ("first","second"))
        assert len(a)==len(b)==N[n]and all(0<=j<30 for j in a+b)
        assert a[:-3]==b[:-3] and sorted(a[-3:])==sorted(b[-3:]) and a!=b
        assert sum(answer(i,a)!=answer(i,b)for i in range(6))==3
        events[n].append([a,b])
    for n in N:assert len(events[n])==(64 if n=="long"else 128)
    assert events["slow"]==events["rest"]==events["new48"]
    assert events["blank"]==events["transfer"]
    assert events["new24"]==[[a[-24:],b[-24:]]for a,b in events["new48"]]
    earlier={tuple(s[-3:])for n in ("long","transfer")for pair in events[n]for s in pair}
    recent={tuple(s[-3:])for pair in events["new24"]for s in pair}
    assert len(recent)==256 and not earlier&recent
    return {n:["".join("abcdef"[answer(j,e)] for e in pair for j in range(6))for pair in v]for n,v in events.items()}


def assess(t):
    ref=panels(t)
    key=lambda v:(v["seed"],v["arm"],v["objective"])
    by=lambda v:(*key(v),v["panel"])
    steps,answers,history=defaultdict(list),defaultdict(list),defaultdict(list)
    for row in t["learning"]:steps[key(row)].append(row)
    for z in t["groups"]:
        assert re.fullmatch("[abcdefx]{12}",z["answers"])
        assert z["j"]==len(answers[by(z)])
        answers[by(z)].append(z["answers"])
    for z in t["turns"]:
        assert z["j"]==len(history[by(z)])
        history[by(z)].append(z)
    fit={}
    for z in t["fits"]:
        k=key(z)
        i,a,r=k
        assert k not in fit and i in (1,2,3)
        assert a in ARMS+("gru5","gru49")and r in METHODS and(a in ARMS or r=="original")
        assert (z["n"],z["width"],z["mac"])==MEASURES[a]
        for g in ("scripts","first","last","source","course","fit","repeat","weights","checkpoint","resume"):
            assert re.fullmatch("[a-f0-9]{64}",z[g])
        seq=steps.pop(k,[])
        if r=="original":
            assert not seq and z["source"]==z["last"]
        else:
            assert [q["step"]for q in seq]==list(range(1,513))
            assert all(0<=q["used"]<=96 and 0<=q["right"]<=128 and
                       all(math.isfinite(float(q[p])) for p in ("align","norm","loss"))for q in seq)
            assert seq[-1]["end"]==z["last"]
            assert all(z[q]==fit[i,a,"original"][q]for q in ("first","course","source","scripts"))
        fit[k]=z
    assert not steps
    digest={}
    responses={}
    for v in t["panels"]:
        k=by(v)
        i,a,r,n=k
        assert key(v)in fit and n in N and k not in digest
        assert v["ticks"]==4*(N[n]+1)+dict(blank=8,rest=8,slow=48).get(n,0)
        assert all(re.fullmatch("[0-9a-f]{64}",v[s])for s in ("data","trace","dynamics"))
        assert math.isfinite(float(v["loss"]))
        digest[k]=v["data"]
        rows=answers.pop(k)
        assert len(rows)==len(ref[n])
        hit=[u==w for u,w in zip("".join(rows),"".join(ref[n]))]
        complete=[u==w for u,w in zip(rows,ref[n])]
        counts=history.pop(k)
        assert len(counts)==N[n]+1 and counts[-1]["good"]==sum(hit)
        prior=len(hit)
        for q in counts:
            assert q["good"]==prior+q["gain"]-q["drop"]
            assert 0<=q["gain"]<=len(hit)-prior and 0<=q["first"]<=q["drop"]<=prior
            prior=q["good"]
        never=len(hit)-sum(q["first"]for q in counts)
        assert 0<=never<=sum(hit)
        responses[k]=(hit,complete)
        orig,old=responses[i,a,"original",n]
        def repair(xx,yy):return sum(ok and not was for was,ok in zip(xx,yy))
        m=[s[j:j+6]for s in rows for j in (0,6)]
        tied=sum("x"in s for s in m)
        repeated=sum(len(set(s))<6 and "x"not in s for s in m)
        t["scores"].append(dict(seed=i,arm=a,objective=r,panel=n,n=len(rows),
            whole=sum(complete),right=sum(hit),never=never,tied=tied,collision=repeated,
            repair=repair(old,complete),spoil=repair(complete,old),gain=repair(orig,hit),loss=repair(hit,orig)))
    assert not history and not answers and len(digest)==len(fit)*len(N)
    for n in N:assert len({v for k,v in digest.items()if k[-1]==n})<=1
    for i in (1,2,3):
        assert len({v["course"]for v in fit.values()if v["seed"]==i})<=1
        for a in ARMS:
            if not all((i,a,r)in fit for r in METHODS):continue
            count=lambda p,r,n:sum(responses[i,p,r,n][1])
            for r in ("match","own"):
                x,y=[count(a,r,n)for n in ("new24","new48")]
                change=lambda n,s:count(a,r,n)-count(a,s,n)
                base=min(change(n,"original")for n in ("new24","new48"))
                mean=min(change(n,"mean")for n in ("new24","new48"))
                early=min(change(n,"original")for n in ("transfer","blank","six"))
                rest,slow=[count(a,r,n)for n in ("rest","slow")]
                good=base>=16 and mean>=12 and early>=-2 and min(x,y)>=96
                t["decisions"].append(dict(seed=i,arm=a,objective=r,new24=x,new48=y,base=base,
                         mean=mean,prior=early,rest=rest,slow=slow,working=int(good),timing=int(good and min(rest,slow)>=96)))
                if a not in ("local","slots"):continue
                other="tied"if a=="slots"else"hybrid"
                if (i,other,r)in fit:
                    u,v=[count(a,r,n)-count(other,r,n) for n in ("new24","new48")]
                    t["matched"].append(dict(seed=i,arm=a,objective=r,target=other,
                                          diff24=u,diff48=v,edge=int(min(u,v)>=12)))


def check():
    t=defaultdict(list)
    for k in ("events","fits","learning","groups","panels","turns"):
        t[k]=list(table("flysettle",k))
    if not t["events"]:
        assert not any(t.values())
        print("FLYSETTLE pending")
        return
    assess(t)
    for k in ("scores","decisions","matched"):assert list(table("flysettle",k))==t[k]
    print("FLYSETTLE",len(t["fits"]),len(t["decisions"]),len(t["matched"]))


if __name__=="__main__":check()
