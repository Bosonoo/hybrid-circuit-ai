"""FLYBEAT. Re-evaluate held transfers and distinguish when correct responses disappear."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flycontact_public import PAIRS,SECRET,FAMILIES,METHODS

KINDS=("match","fixed")+METHODS
OUT=("good","last","earlier","shorter","never")


def target(e,j):
    x,y=PAIRS[e%15]
    return "abcdef"[x+y-j if e<15 and j in (x,y)else j]


def grade(t):
    key=lambda z:(z["seed"],z["arm"],z["route"])
    reports={}
    for q in t["fits"]:
        i,a,r=k=key(q)
        assert i in (1,2,3)and a in FAMILIES and r in KINDS and k not in reports
        assert all(re.fullmatch("[a-f0-9]{64}",q[p])for p in
           ("source","model","exam","replay","saved","inputs","opening","scripts"))
        assert q["recognised"]in range(181)
        reports[k]=q
    for q in t["fixtures"]:
        assert key(q)in reports and key(q)[:2]==(1,"slots")
        assert min(q["earlier"],q["padded"],q["changed"])>=0
        assert q["choices_same"]==1 and q["changed"]<=8
    traces={}
    for q in t["sweeps"]:
        k=key(q)
        assert k in reports and 1<=q["width"]<=8 and 0<=q["event"]<30
        ix=k+(q["event"],q["width"])
        assert ix not in traces
        ticks=q["lit"]+"".join(q["blank"+str(j)]for j in range(1,10))
        assert re.fullmatch("[abcdefx]{60}",ticks)
        for b,p in ((0,"lit"),(1,"one"),(9,"nine")):
            for j in range(6):
                u=q[p+str(j)]
                assert abs(u)<=12000001
                if abs(u)>2:assert (ticks[b*6+j]==target(q["event"],j))==(u>0)
        traces[ix]=ticks
    assert len(traces)==len(reports)*240
    dominant=defaultdict(list)
    for key0 in reports:
        i,a,r=key0
        d=dict(seed=i,arm=a,route=r)
        def at(e,j,k,b):return traces[key0+(e,k)][b*6+j]
        performance=[]
        for n in range(1,9):
            summary=Counter()
            for e in range(30):
                for j in range(6):
                    goal=target(e,j)
                    old="abcdef"[j]
                    changed=goal!=old
                    cls="move"if changed else "aside"if e>=15 else "unrelated"
                    for t0,b in (("lit",0),("one",1),("nine",9)):
                        ok=at(e,j,n,b)==goal
                        summary[cls+t0]+=ok
                        if changed and e in SECRET:summary["held"+t0]+=ok
                    if changed:
                        summary["stale"]+=int(at(e,j,n,1)==old)
                        summary["ties"]+=int(at(e,j,n,1)=="x")
            t["timing"].append(dict(**d,width=n,**summary))
            performance.append(summary)
        for panel in ("all","held"):
            classes=Counter()
            for e in range(15):
                if panel=="held"and e not in SECRET:continue
                for j in PAIRS[e]:
                    goal=target(e,j)
                    for n in (3,4,5):
                        if at(e,j,n,1)==goal:label="good"
                        elif at(e,j,n,0)==goal:label="last"
                        elif any(at(e,j,x,0)==goal for x in range(1,n)):label="earlier"
                        elif any(at(e,j,x,1)==goal for x in range(1,n)):label="shorter"
                        else:label="never"
                        classes[label]+=1
            assert sum(classes.values())==(90 if panel=="all"else 18)
            n=sum(classes.values())-classes["good"]
            result=next((k for k in OUT[1:]if n and classes[k]*5>=3*n),"none")
            t["loss"].append(dict(**d,panel=panel,total=sum(classes.values()),wrong=n,
                             **{k:classes[k]for k in OUT},dominant=result))
            if panel=="all":leader=result if n>=12 else "none"
        across=leader if leader==result else "none"
        dominant[a,r].append(across)
        pulse=[q["moveone"]for q in performance]
        clean=min(q["unrelatedone"]+q["asideone"]for q in performance[2:5])
        ok=min(pulse[2:5])>=27 and clean==150 and reports[key0]["recognised"]==180
        t["decisions"].append(dict(**d,alternating=int(pulse==[30,0]*4),corroborated=across,
                  stable=int(ok),worst=min(pulse[2:5]),nonchange=clean))
    for (a,r),v in sorted(dominant.items()):
        if len(v)==3:t["agreement"].append(dict(arm=a,route=r,result=v[0]if len(set(v))==1 else "none"))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","fixtures","sweeps"):t[k]=list(table("flybeat",k))
    grade(t)
    for k in ("timing","loss","decisions","agreement"):assert t[k]==list(table("flybeat",k)),k
    print("FLYBEAT",len(t["fits"]),len(t["sweeps"]),t["agreement"])


if __name__=="__main__":check()
