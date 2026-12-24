"""FLYSETTLER. Verify all contacts, paired outcomes and decisions independent of torch."""
from collections import defaultdict
import re,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flyswap_public import answer
from test_flyfold_public import MEASURES

ARMS=("slots","tied")
METHODS=("original","fixed","varied")
N={"transfer":3,"blank":3,"six":6,"new48":48,"rest":48,"slow":48,
   "three":48,"four":48,"five":48,"sixpulse":48,"mixed":48,"reverse":48}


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
    for n in N:assert len(events[n])==128
    assert events["slow"]==events["rest"]==events["new48"]
    assert events["blank"]==events["transfer"]
    assert events["three"]==events["four"]==events["five"]==events["sixpulse"]==events["mixed"]==events["reverse"]
    earlier={tuple(s[-3:])for n in ("new48","transfer")for pair in events[n]for s in pair}
    recent={tuple(s[-3:])for pair in events["three"]for s in pair}
    for j,q in enumerate(t["rhythms"]):
        assert q["j"]==j and q["visible"][0]=="d"
        assert sorted(q["visible"][1:])==list("3"*16+"4"*16+"5"*16)
    assert len(t["rhythms"])==128 and len({q["visible"]for q in t["rhythms"]})==128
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
        assert a in ARMS and r in METHODS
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
        assert v["ticks"]==4*(N[n]+1)+dict(blank=8,rest=8,slow=48,four=48,five=96,sixpulse=144,mixed=48,reverse=48).get(n,0)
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
    mix={}
    for i in (1,2,3):
        for a in ARMS:
            if not all((i,a,r) in fit for r in METHODS):continue
            wins={}
            for r in METHODS:
                val=lambda n:responses[i,a,r,n][1]
                wins[r]=[x and y for x,y in zip(val("mixed"),val("reverse"))]
                mix[i,a,r]=sum(wins[r])
                t["joint"].append(dict(seed=i,arm=a,course=r,both=sum(wins[r]),
                    gain=sum(x and not y for x,y in zip(wins[r],wins["original"])),
                    spoiled=sum(not x and y for x,y in zip(wins[r],wins["original"]))))
            count=lambda r,n:sum(responses[i,a,r,n][1])
            w=sum(wins["varied"])
            lead=w-max(sum(wins[u])for u in ("original","fixed"))
            low=min(count("varied",n)for n in ("three","four","five"))
            early=min(count("varied",n)-count("original",n)for n in ("transfer","blank","six","new48","rest"))
            extra=count("varied","sixpulse")
            ok=w>=96 and lead>=16 and low>=96 and early>=-2
            t["decisions"].append(dict(seed=i,arm=a,both=w,lead=lead,constant=low,earlier=early,
                         extra=extra,timing=int(ok),extension=int(ok and extra>=96)))
        if all((i,a,"varied")in mix for a in ARMS):
            gain=mix[i,"slots","varied"]-mix[i,"tied","varied"]
            low=min(sum(responses[i,"slots","varied",n][1])-sum(responses[i,"tied","varied",n][1])
                    for n in ("three","four","five"))
            t["matched"].append(dict(seed=i,gain=gain,minimum=low,advantage=int(gain>=12 and low>=-6)))


def check():
    t=defaultdict(list)
    for k in ("events","rhythms","fits","learning","groups","panels","turns"):
        t[k]=list(table("flysettler",k))
    if not t["events"]:
        assert not any(t.values())
        print("FLYSETTLER pending")
        return
    assess(t)
    for k in ("scores","joint","decisions","matched"):assert list(table("flysettler",k))==t[k]
    parents={(z["seed"],z["arm"],z["panel"]):z["trace"]for z in table("flysettle","panels")
             if z["objective"]=="match"and z["panel"]in ("transfer","blank","six","new48","rest","slow")}
    for v in t["panels"]:
        k=v["seed"],v["arm"],v["panel"]
        if v["objective"]=="original"and v["panel"]in ("transfer","blank","six","new48","rest","slow"):
            assert parents[k]==v["trace"]
    print("FLYSETTLER",len(t["fits"]),len(t["decisions"]),len(t["matched"]))


if __name__=="__main__":check()
