"""CUSTODY. Recompute every group from unassisted outcome indicators."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twill_cases import KEYS,PAIRS,EXTRA
from incharacter_cases import TYPES

from custody_cases import ARMS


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
    thresholds=[]
    gains=[]
    for p in PAIRS:
        target=sides["around",p]
        threshold=60 if p=="unknown_take"else 72
        need=12 if p=="unknown_take"else 15
        thresholds.append(len(target)>=threshold)
        for a in ARMS:
            if a=="around":continue
            ref=sides[a,p]
            delta=len(target)-len(ref)
            if a in ("linked","wrong"):gains.append(delta>=need)
            t["effects"].append(dict(seed=i,panel=p,control=a,prior=len(ref),after=len(target),
                 delta=delta,repaired=len(target-ref),spoiled=len(ref-target)))
    enough=min(len(held["around",k])for k in ("active","passive","joined"))>=70
    loss=max(len(held["linked",k])-len(held["around",k])for k in ("common","active","joined"))
    retain=all(z["prior"]-z["correct"]<=2 and (z["task"]!="stop"or z["lost"]==0)
               for z in choose(t,"skills",i,"around"))
    def diff(p,a):return len(sides["around",p])-len(sides[a,p])
    extra=diff("unknown_take","early")
    gate=min(diff(p,"gru")for p in ("fresh_take","unknown_take"))
    stories=len(visits["around"])
    lead=stories-max(len(visits[k])for k in ("linked","wrong"))
    written=stories>=6 and lead>=3
    narrow=all(thresholds+gains)and enough and loss<=3 and retain
    t["decision"].append(dict(seed=i,jobs=int(all(thresholds)),gains=int(all(gains)),
            other=int(enough),loss=loss,retain=int(retain),protected=int(narrow),early=extra,
            timing=int(extra>=10),gru=gate,advantage=int(gate>=10),
            plots=stories,lead=lead,story_gate=int(written),passed=int(narrow and written)))
