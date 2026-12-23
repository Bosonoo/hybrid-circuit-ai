"""TWILL. Recompute every group from unassisted outcome indicators."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twill_cases import KEYS,PAIRS,EXTRA
from incharacter_cases import TYPES

ARMS=("linked","turn","tied","current","gru")


def choose(t,kind,i,a):
    return [z for z in t[kind] if z["seed"]==i and z["arm"]==a]


def combine(t,i):
    held={}
    visits={}
    sides={}
    keep={}
    for a in ARMS:
        rows=choose(t,"jobs",i,a)
        assert len(rows)==len(KEYS)*96
        for p in KEYS:
            records=[r for r in rows if r["panel"]==p]
            assert len(records)==96 and len({(r["j"],r["d"])for r in records})==96
            yes={(r["j"],r["d"])for r in records if r["exact"]}
            held[a,p]=yes
            t["panels"].append(dict(seed=i,arm=a,panel=p,n=len(records),jobs=len(yes),
                groups=sum(all((j,d)in yes for d in range(4))for j in range(24)),
                empty=sum(r["empty"]for r in records),stopped=sum(r["ended"]for r in records),
                masked=sum(r["blocked"]for r in records)))
        for p,q in PAIRS.items():
            one=held[a,p]
            two={(j,d^2)for j,d in held[a,q]}
            sides[a,p]=one&two
            t["pairs"].append(dict(seed=i,arm=a,panel=p,n=96,both=len(one&two),
                take_only=len(one-two),give_only=len(two-one),neither=96-len(one|two)))
        story=choose(t,"stories",i,a)
        assert len(story)==24 and len({(x["panel"],x["j"])for x in story})==24
        x,y=({r["j"]for r in story if r["panel"]==p and r["complete"]}for p in EXTRA)
        visits[a]=x&y
        t["writing"].append(dict(seed=i,arm=a,stories=24,pairs=len(x&y),take=len(x),give=len(y),
             **{k:sum(r[k] for r in story)for k in ("name","role","tool","signal","event","right",
             "complete","words","lines","copied","exact_copy","spans","shared","repeats","blocked")}))
        for k in TYPES[4:]:
            records=[r for r in choose(t,"old",i,a)if r["task"]==k]
            assert len(records)==24
            cur=keep[a,k]={r["j"]for r in records if r["exact"]}
            first=keep["linked",k]
            t["skills"].append(dict(seed=i,arm=a,task=k,prior=len(first),correct=len(cur),
                       lost=len(first-cur),gained=len(cur-first)))
    tests={}
    for p in PAIRS:
        yes=sides["turn",p]
        other=max(len(sides[a,p])for a in ARMS if a!="turn")
        base=sides["linked",p]
        tests[p]=int(len(yes)>=(60 if p=="unknown_take"else 72)
                     and (p=="unknown_take"or len(yes)-other>=15))
        t["effects"].append(dict(seed=i,panel=p,before=len(base),after=len(yes),best=other,
            delta=len(yes)-other,repairs=len(yes-base),spoils=len(base-yes),meets=tests[p]))
    short=all(len(held["turn",k])>=70 for k in ("active","passive","joined"))
    costs={k:len(held["linked",k])-len(held["turn",k])for k in ("common","active","joined")}
    retain=all(r["prior"]-r["correct"]<=2 and (r["task"]!="stop"or r["lost"]==0)
               for r in choose(t,"skills",i,"turn"))
    plots=len(visits["turn"])
    lead=plots-max(len(visits[k])for k in ARMS if k!="turn")
    eligible=all(z["delta"]>=15 for z in t["effects"] if z["seed"]==i and z["panel"]!="unknown_take")
    write=plots>=6 and lead>=3
    t["decision"].append(dict(seed=i,compatible=int(short),loss=max(costs.values()),
          retain=int(retain),story=plots,story_lead=lead,story_gate=int(write),
          next_study=int(eligible and costs["common"]<=3),
          passed=int(all(tests.values())and short and max(costs.values())<=3 and retain and write)))
