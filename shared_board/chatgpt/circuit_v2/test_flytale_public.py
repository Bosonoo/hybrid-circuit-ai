"""Verify synthetic owner choices from the event pairs without torch or weights."""
from collections import defaultdict
import sys,math,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyvault_cases as gen
from test_propername_public import table
from test_flycontact_public import truth

SETS=("familiar","contrast","reword","combined","pause","far","opposite","canonical")
MODES=("hard","cross","ideal","soft")
READERS=dict(slots="rc",tied="gru")
SPEC=dict(rc=(2310,144),gru=(2274,108))
SIZE=dict(slots=(213,30),tied=(219,30))


def universe():
    t={}
    for n in (12,96):
        a=[z[:2]for z in gen.build(n)]
        t[n]=truth(a)
        if n==12:
            q=[]
            for v,_ in a[:24]:
                left=v[:-1]+(v[-1]%15,)
                right=v[:-1]+(left[-1]+15,)
                q.append((left,right))
            t[0]=truth(q)
    assert len(t[12])==len(t[96])==48
    assert all(sum(x!=y for x,y in zip(w[:6],w[6:]))==2 for w in t[0])
    return {k:t[0 if k in SETS[-2:]else 96 if k=="far"else 12]for k in SETS}


def score(stamp,sets,gold):
    p=stamp["panel"]
    n=96 if p=="far"else 12
    count=len(gold)
    assert len(sets)==count
    a=defaultdict(int)
    for j,(v,ans) in enumerate(zip(sets,gold)):
        assert v["j"]==j and v["target"]==ans
        z,early=v["answer"],v["before"]
        assert all(re.fullmatch("[abcdefx]{12}",m)for m in (z,early))
        if p=="canonical"and stamp["mode"]!="ideal":assert z[:6]==z[6:]
        a["ties"]+=z.count("x")
        a["whole"]+=int(z==ans)
        for s,w,b in zip(z,ans,early):
            a["final"]+=s==w
            a["prior"]+=w==b
            a["repairs"]+=int(s==w and b!=w)
            a["spoils"]+=int(s!=w and b==w)
        for k in range(6):
            group="changed" if ans[k]!=ans[k+6]else"same"
            a[group]+=int(z[k]==ans[k]and z[k+6]==ans[k+6])
            a["flips"]+=int(z[k]!=z[k+6])
        for k in ("start","opening","quiet","clear","always"):assert 0<=v[k]<=12
        for k in ("kinds","people","events"):assert 0<=v[k]<=12*n
        for k in ("start","opening","events","kinds","people","extra","quiet","clear","always","steps"):
            a[k]+=v[k]
        assert v["events"]<=min(v["kinds"],v["people"])
        assert v["always"]<=sum(u==w for u,w in zip(z,ans))
        assert v["clear"]<=min(v["quiet"],v["opening"])
        assert v["extra"]>=12-v["quiet"]
        if stamp["mode"]=="ideal":
            assert v["clear"]==12 and v["events"]==12*n and not v["extra"]
    total=12*count
    assert a["prior"]+a["repairs"]-a["spoils"]==a["final"]
    assert a["changed"]<=sum(x!=y for v in gold for x,y in zip(v[:6],v[6:]))
    read=int(100*a["events"]>=99*total*n and 100*a["quiet"]>=95*total)
    return dict(**stamp,groups=count,n=total,length=n,reading=read,**dict(a))


def grade(t):
    gold=universe()
    labels={}
    curricula={}
    for v in t["learning"]:
        i,k=v["seed"],v["reader"]
        assert math.isfinite(float(v["loss"]))and math.isfinite(float(v["grad"]))
        assert v["step"]in range(1,769)and i in (1,2,3)
        key=(i,v["step"])
        assert v["stream"]==curricula.setdefault(key,v["stream"])
        assert (i,k,v["step"])not in labels
        labels[i,k,v["step"]]=v["net"]
    fits={}
    for v in t["fits"]:
        i,k=v["seed"],v["reader"]
        assert (v["n"],v["width"])==SPEC[k]and v["steps"]==768 and v["checked"]==10
        assert v["last"]==labels[i,k,768]
        assert (i,k)not in fits
        fits[i,k]=v["last"]
        assert all((i,k,j)in labels for j in range(1,769))
    assert len(labels)==len(fits)*768
    proof={}
    for v in t["runs"]:
        i,a=v["seed"],v["arm"]
        assert (i,a)not in proof and all(v[k]==fits[i,k]for k in SPEC)
        assert (v["core"],v["capacity"])==SIZE[a]
        assert v["n"]==v["core"]+SPEC[READERS[a]][0]and v["width"]==v["capacity"]+SPEC[READERS[a]][1]
        proof[i,a]=v
    keys={}
    for v in t["blocks"]:
        nm=(v["panel"],v["j"])
        for k in ("length","judge","seen"):
            assert keys.setdefault((nm,k),v[k])==v[k]
        a=v["arm"]
        mode=v["mode"]
        if mode!="ideal":
            read=READERS[a]if mode!="cross"else ("rc"if a=="tied"else"gru")
            assert keys.setdefault((v["seed"],nm,read),v["reader"])==v["reader"]
        else:assert keys.setdefault((nm,"perfect"),v["levels"])==v["levels"]
    assert len(t["blocks"])==len(proof)*336
    for v in t["restore"]:
        assert v["panel"]=="contrast"and v["mode"]!="ideal"and v["cut"]==14
        assert 0<=float(v["gap"])<1e-4
    assert len(t["restore"])==len(proof)*3
    source=defaultdict(list)
    for r in t["groups"]:source[tuple(r[k]for k in ("seed","arm","panel","mode"))].append(r)
    diag={}
    for i,a in sorted(proof):
        for k in MODES:
            tag=dict(seed=i,arm=a,mode=k)
            scores={}
            for p in SETS:
                rows=source.pop((i,a,p,k))
                cur=score(dict(**tag,panel=p),rows,gold[p])
                t["panels"].append(cur)
                scores[p]=cur
            short=min(scores[p]["whole"]for p in SETS[:5])
            delay=scores["contrast"]["whole"]-scores["pause"]["whole"]
            far=scores["far"]["whole"]
            effect=scores["opposite"]["whole"]
            diff=effect-scores["canonical"]["whole"]
            heard=min(scores[p]["reading"]for p in SETS[:5])
            passed=int(k=="hard"and short>=40 and delay<=2 and far>=32 and effect>=20 and diff>=16 and heard==1)
            diag[i,a,k]=scores
            t["decision"].append(dict(**tag,minimum=short,loss=delay,long=far,opposite=effect,
                                      margin=diff,read=heard,passed=passed))
    assert not source
    for i in (1,2,3):
        if (i,"slots")in proof and (i,"tied")in proof:
            gaps={}
            for k,other in (("hard","hard"),("cross","cross"),("rc","cross"),("gru","hard")):
                left="hard"if k=="rc"else"cross"if k=="gru"else k
                gaps[k]=min(diag[i,"slots",left][p]["whole"]-diag[i,"tied",other][p]["whole"]for p in SETS[:5])
            t["compare"].append(dict(seed=i,**gaps,margin=int(min(gaps.values())>=8)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","learning","runs","blocks","restore","groups"):t[k]=list(table("flytale",k))
    grade(t)
    for k in ("panels","decision","compare"):assert t[k]==list(table("flytale",k)),k
    print("FLYTALE",len(t["fits"]),len(t["runs"]),t["compare"])


if __name__=="__main__":check()
