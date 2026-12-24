"""FLYONSET. Verify from tiny controls, public answers and contact counts without torch."""
from pathlib import Path
from collections import defaultdict
import sys,math,re,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flycontact_public import build,truth,endings,labels,measure,FAMILIES,MEASURES
from test_flybeat_public import target

MODES=("steady","change","leak","late","three","release")
N=dict(transfer=3,six=6,refthree=48,reffour=48,refmixed=48,refreverse=48,refsixpulse=48,
       short=6,constant=96,mixed=96,reverse=96,longpause=96,single=1,double=2,merged=1,noise=1)
TINY=("single","double","merged","noise")
AUTH=[target(i//6,i%6)!="abcdef"[i%6]for i in range(180)]


def book(t):
    orig,e=endings()
    last=build(704,768,750719,607941,48)
    fresh=build(768,792,620821,123979,96)
    assert len(t["events"])==len(fresh)==24
    space=random.Random(246671)
    for j,(x,y,w)in enumerate(fresh):
        v=list(range(1,5))*24
        space.shuffle(v)
        assert t["events"][j]==dict(j=j,left="p"+"_".join(map(str,x)),right="p"+"_".join(map(str,y)),
                                      dwell="d"+"".join(map(str,w)),pause="s"+"".join(map(str,v)))
    freshref=truth([(x,y)for x,y,w in fresh])
    held=truth([(x,y)for x,y,w in last])
    goal={n:held if n.startswith("ref")else freshref for n in N}
    goal.update(transfer=truth(orig[:128]),six=truth(e),short=truth([(x[-6:],y[-6:])for x,y,w in fresh]))
    for k in TINY:
        word="".join("abcdef"[j%6]if k in ("double","merged")else target(j//6,j%6)for j in range(180))
        goal[k]=[word[i:i+12]for i in range(0,180,12)]
    return goal


def grade(t):
    expected=book(t)
    key=lambda v:(v["seed"],v["arm"])
    role=lambda v:(*key(v),v["mode"],v["panel"])
    ans,marks=labels(t,role)
    snapshots=set()
    for v in t["states"]:
        idx=role(v)
        assert v["mode"]in MODES and v["panel"]in ("mixed","single")and idx not in snapshots
        assert (v["cut"]>=9 if v["panel"]=="mixed"else v["cut"]==2)
        assert all(re.fullmatch("[0-9a-f]{64}",v[q])for q in ("identity","file"))
        snapshots.add(idx)
    fits={}
    for v in t["fits"]:
        i,a=tag=key(v)
        assert i in (1,2,3)and a in FAMILIES and tag not in fits
        assert v["n"]==MEASURES[a][0]and v["live"]==25
        assert all(re.fullmatch("[0-9a-f]{64}",v[q])for q in ("parent","model","exam","replay","code"))
        fits[tag]=v
        for m in MODES:
            for k in ("mixed","single"):snapshots.remove((*tag,m,k))
    assert not snapshots
    panels={}
    groups={}
    score={}
    small={}
    worlds={}
    for v in t["panels"]:
        i,a,m,k=idx=role(v)
        assert idx not in panels and k in N and m in MODES and key(v)in fits
        assert all(re.fullmatch("[0-9a-f]{64}",v[q])for q in ("source","traces","history"))
        assert 0<=float(v["steps"])<=v["total"]+.01 and math.isfinite(float(v["loss"]))
        identity=(v["source"],v["times"],v["total"])
        assert worlds.setdefault(k,identity)==identity
        raw=ans.pop(idx)
        trace=marks.pop(idx)
        assert len(trace)==N[k]+1
        value=measure(expected[k],raw,trace)
        assert v["exact"]==value["never"]
        panels[idx]=v
        groups[idx]={j for j,r in enumerate(raw)if r==expected[k][j]}
        score[idx]=value
        z=dict(seed=i,arm=a,mode=m,panel=k)
        t["scores"].append(dict(**z,**value,opening=trace[0]["good"],
              repairs=sum(u["gain"]for u in trace),spoils=sum(u["drop"]for u in trace)))
        if k in TINY:
            hit=[s==c for s,c in zip("".join(expected[k]),"".join(raw))]
            assert len(hit)==180
            changes=sum(u and v for u,v in zip(hit,AUTH))
            other=sum(u and not v for u,v in zip(hit[:90],AUTH[:90]))
            imagined=sum(hit[90:])
            assert changes+other+imagined==sum(hit)
            rec=dict(**z,active=changes,other=other,imagined=imagined)
            small[idx]=rec
            t["tiny"].append(rec)
    assert not ans and not marks and len(panels)==len(fits)*len(MODES)*len(N)
    summary={}
    for tag in fits:
        i,a=tag
        for m in MODES:
            p=(*tag,m)
            for k in ("traces","history"):
                assert panels[p+("single",)][k]==panels[p+("merged",)][k]
            arm=lambda k:small[p+(k,)]["active"]
            assert arm("single")+arm("merged")<=30
            g=lambda k:groups[p+(k,)]
            joint=g("mixed")&g("reverse")&g("longpause")
            earlier=set.intersection(*(groups[(*tag,"steady",n)]for n in ("mixed","reverse","longpause")))
            num=len(joint)
            old=len(groups[(*tag,"steady","constant")])
            const=len(g("constant"))
            base=min(len(g("transfer")),len(g("six")))
            opening=min(score[p+(k,)]["right"]for k in ("single","double"))
            cond=base>=120 and len(g("short"))>=20 and num>=18 and num-len(earlier)>=12
            cond=cond and const>=old-1 and opening==180 and arm("noise")>=24
            cond=cond and all(panels[p+(k,)]["exact"]>=0 and
                    next(z for z in t["scores"]if role(z)==p+(k,))["opening"]==len(expected[k])*12 for k in N)
            rec=dict(seed=i,arm=a,mode=m,prior=base,short=len(g("short")),constant=const,
                 mixed=len(g("mixed")),reverse=len(g("reverse")),longpause=len(g("longpause")),
                 joint=num,repaired=len(joint-earlier),spoiled=len(earlier-joint),
                 single=arm("single"),double=arm("double"),noise=arm("noise"),passed=int(cond))
            summary[p]=rec
            t["joint"].append(rec)
    for i in (1,2,3):
        if all((i,a)in fits for a in FAMILIES):
            x,y=[summary[i,a,"change"]for a in FAMILIES]
            diff=x["joint"]-y["joint"]
            t["family"].append(dict(seed=i,primary=x["joint"],control=y["joint"],
                                 gap=diff,passed=x["passed"],specific=int(x["passed"]and diff>=8)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","states","events","panels","groups","turns"):t[k]=list(table("flyonset",k))
    assert t["fits"]
    grade(t)
    for k in ("scores","tiny","joint","family"):assert t[k]==list(table("flyonset",k)),k
    print("FLYONSET",len(t["panels"]),t["family"])


if __name__=="__main__":check()
