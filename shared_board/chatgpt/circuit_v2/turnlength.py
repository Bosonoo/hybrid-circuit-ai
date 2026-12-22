"""TURNLENGTH. A fixed retrospective policy on the logged pre-access attempt.
All inputs are public numeric tables. Never read the actual answer's step count.
"""
import csv
import io
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from secondglance import ROOT,case,subject,subset,collect,opposite,effect,tail,STORY,TRIALS

MINIMUM=8
Q=(*STORY,"job","object")
BASE=("all","never","confidence","wording","shuffled","exchange")
ARMS=("duration","earlier","published","duration_alone","opposite","displaced",*BASE)


def decide(prior,count):
    # This accepts only two pre-access signals. The diagnostic cost of
    # inspecting is charged after a choice. No contact with the reader here.
    assert int(count)==count and 1<=count<=12
    return int(prior>0 and count>=MINIMUM)


def material(root,new):
    ready={tag:table for tag,_,table in collect(root,new)}
    tag="storyglassr_" if new else "storyglass_"
    for r in subset(root,tag+"evidence",ready,new):
        b=ready[subject(r)][case(r)]
        assert "effort" not in b
        b["effort"]=int(r["effort"])
    for r in subset(root,tag+("trials" if new else "choices"),ready,new):
        key=r["rule"]
        if key in BASE and key not in ("exchange","all","never"):
            d=ready[subject(r)][case(r)]["levels"]
            assert key not in d
            d[key]=float(r["current" if new else "level"])
    return ready


def schedule(table):
    assert set(table)==set(TRIALS)
    plan={}
    for k in TRIALS:
        row=table[k]
        q=Q.index(k[3])
        shift=(*k[:3],Q[(q+2)%4])
        scores=row["levels"]
        old=scores.get("raw",scores["choose"])
        steps=row["effort"]
        arms={m:int(scores[m]>0) for m in BASE}
        plan[k]=dict(duration=decide(old,steps),earlier=int(old>0),
             published=int(scores["choose"]>0),duration_alone=decide(1,steps),
             opposite=decide(old,table[opposite(k)]["effort"]),
             displaced=decide(old,table[shift]["effort"]),**arms)
        assert effect(row,plan[k]["published"])==row["score"]
        assert arms["never"]==0 and arms["all"]==1
    return plan


def roll(table,plan,keys,arm):
    pt=[(k,effect(table[k],plan[k][arm])) for k in keys]
    sums={v:sum(d[v] for _,d in pt) for v in pt[0][1]}
    goal=sum(table[k]["effort"]>=MINIMUM for k,_ in pt)
    long_hits=sum(d["strict"]*table[k]["long"] for k,d in pt)
    prompts=len({k[:2] for k,d in pt if d["strict"]})
    return dict(n=len(pt),length_met=goal,prompts=prompts,long_strict=long_hits,**sums)


def flip(table,plan,arm):
    gaps=[0]*12
    for p,j,d,q in TRIALS:
        if d==1 or q!="next":
            continue
        a=(p,j,0,q)
        b=opposite(a)
        def potential(k):
            y=table[k]["answers"]
            return y["paper"]["hit"]-y["none"]["hit"]
        gaps[j]+=(plan[a][arm]-plan[b][arm])*(potential(a)-potential(b))
    return sum(gaps),tail(gaps)


def results(table):
    plan=schedule(table)
    groups={"all":TRIALS,"plain":[k for k in TRIALS if k[3] in STORY]}
    groups.update({q:[k for k in TRIALS if k[3]==q] for q in Q})
    t={(g,m):roll(table,plan,keys,m) for g,keys in groups.items() for m in ARMS}
    a=t["plain","duration"]
    gap,extreme=flip(table,plan,"duration")
    cost=min(a["value10"]-t["plain",m]["value10"] for m in BASE)
    lost=max(t[q,"never"]["hit"]-t[q,"duration"]["hit"] for q in Q[2:])
    added=t["all","duration"]["value10"]-t["all","earlier"]["value10"]
    shuffled=t["all","duration"]["value10"]-t["all","displaced"]["value10"]
    difference=a["hit"]-t["plain","earlier"]["hit"]
    prior=int(a["hit"]>=24 and a["hit"]-t["plain","never"]["hit"]>=8
       and a["spoiled"]<=2 and a["strict"]>=6 and a["prompts"]>=3
       and a["long_strict"]>=3 and cost>=20 and lost<=1 and 20*extreme<=4096)
    totals=dict(edge10=cost,lost=lost,added10=added,over_displaced10=shuffled,
             plain_delta=difference,flip_gap=gap,extreme=extreme,flips=4096,
             original_gate=prior,passed=int(prior and added>=40 and shuffled>=40 and difference>=-2))
    return t,totals,plan


def examine(root):
    out=defaultdict(list)
    for new in (False,True):
        tables=material(root,new)
        for tag,table in sorted(tables.items()):
            a,i,k=tag
            who=dict(writer=a,seed=i,course=k,exam="new" if new else "prior")
            t,x,v=results(table)
            out["verdict"].append(dict(**who,**x))
            for (group,arm),r in t.items():
                out["totals"].append(dict(**who,task=group,arm=arm,**r))
            for q in TRIALS:
                out["choices"].append(dict(**who,panel=q[0],j=q[1],draw=q[2],question=q[3],
                         attempt=table[q]["effort"],**v[q]))
    return out


def public(build=False,root=ROOT):
    data=examine(root)
    assert data and not sys.flags.optimize
    for key,rows in data.items():
        for start in range(0,len(rows),3200):
            dst=root/("turnlength_%s_%02d.csv"%(key,1+start//3200))
            out=io.StringIO()
            w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows[start:start+3200])
            text=out.getvalue()
            assert len(text.encode())<900000
            if build and (not dst.exists() or dst.read_text(encoding="utf8")!=text):
                dst.write_text(text,encoding="utf8",newline="\n")
            assert dst.read_text(encoding="utf8")==text
    return data


if __name__=="__main__":
    for r in public("--build" in sys.argv)["verdict"]:
        print(*r.values())
