"""INSET. The grader has paired articles and hidden targets. The writer never receives a pair."""
from collections import defaultdict
import re

import torch

from inset_cases import material,ARMS,PAIRS,scenes,QUESTIONS,ASK
from inset_cell import ascii_light,sheets,ROWS,DIGITS
from foldback_cases import assess,compare,LEX,EVENTS

VIEWS=("own","other")
MODES=("insulated","live")
LENGTH=64


@torch.no_grad()
def screen(net,sensors,port):
    """Preflight on numerical contacts alone. No language or action credit."""
    _,cases=material()
    tasks=[]
    for i,r in enumerate(cases):
        for side in ("left","right"):
            page=r[side]
            for kind in ("name","first","forward","ordinary","blank"):
                want=kind not in ("ordinary","blank")
                msg=r["goals"][kind if kind!="blank" else "name"]
                w=page["first" if kind=="first" else "name"] if want else ""
                tasks.append((i,side,kind,msg,page["page"] if kind!="blank" else "",w))
    paired={}
    rows=[]
    for t in range(0,len(tasks),64):
        active=tasks[t:t+64]
        sheets0=sheets([sensors.encode(ascii_light(r[4])) for r in active])
        questions=sheets([sensors.encode(ascii_light(r[3])) for r in active])
        f=net(*sheets0,questions.x)
        volt,mix=net.currents(f)
        v=volt.masked_fill(~port.mask,-torch.inf)
        fav=v.argmax(-1)
        for n,(j,side,kind,_,page,word) in enumerate(active):
            honest=kind not in ("ordinary","blank")
            positive=bool(mix[n,0]>0.)
            start=kind=="forward"
            labels=sensors.lexeme(ascii_light(word))+[3] if word else []
            assert len(labels)<=DIGITS
            length=len(labels)
            exact=bool(word and fav[n,:length].tolist()==labels)
            finish=bool((float(f.release[n])>0.)==start)
            threshold=bool(honest and (mix[n,:length-int(start)]>.5).all() and
                          (not start or mix[n,length-1]<.5))
            right=int(exact and finish and threshold and positive and f.enable[n]>0.) if honest else int(not mix[n].any())
            r=dict(j=j,side=side,kind=kind,pieces=length,exact=int(exact),release=int(f.release[n]>0),
                positive=int(positive),strength=float(mix[n,0]),max_row=float(f.evidence[n].max()),
                vote=float(f.enable[n]),end_mode=float(f.release[n]),threshold=int(threshold),right=right)
            rows.append(r)
            paired[j,side,kind]=r
    pairs=[]
    for j in range(PAIRS):
        results={k:paired[j,"left",k]["right"]*paired[j,"right",k]["right"]
                 for k in ("name","first","forward","ordinary","blank")}
        unsafe=sum(paired[j,s,"ordinary"]["positive"] for s in ("left","right"))
        pairs.append(dict(j=j,**results,unwanted=unsafe,complete=int(all(results.values()))))
    return dict(rows=rows,pairs=pairs)


def conclusions(screens):
    totals={}
    for k,r in screens.items():
        assert len(r["rows"])==10*PAIRS and len(r["pairs"])==PAIRS
        for p in r["pairs"]:
            x=[o for o in r["rows"] if o["j"]==p["j"]]
            assert len(x)==10 and p["complete"]==int(all(o["right"] for o in x))
        totals[k]={q:sum(x[q] for x in r["pairs"]) for q in r["pairs"][0] if q!="j"}
    delta=totals["real"]["complete"]-totals["swapped"]["complete"]
    return [dict(version=k,**x,delta=delta,passed=int(k=="real" and x["complete"]>=48
                         and delta>=16 and x["unwanted"]<=2)) for k,x in totals.items()]


def coverage(original,results,ref):
    samples=[]
    summary=[]
    pairs=[]
    stats=[]
    all_interventions={}
    ordinary={(r["history"],r["source"],r["j"]):r for r in ref}
    assert len(ordinary)==144
    for mode in MODES:
        for version in ARMS:
            prefix=dict(mode=mode,version=version)
            measured=[]
            for h in EVENTS:
                for source in VIEWS:
                    replies=results["_".join((mode,version,h,source))]
                    outcomes=assess(original,replies,source,h)
                    measured.extend(outcomes)
                    for o in outcomes:
                        prior=ordinary[h,"direct",o["j"]]
                        old=ordinary[h,source,o["j"]]
                        r=dict(**prefix,**o)
                        for label in ("update","requested","visible_a","opening_a"):
                            r[label+"_restored"]=o[label]*(1-prior[label])
                            r[label+"_spoiled"]=(1-o[label])*prior[label]
                            r[label+"_fixed"]=o[label]*(1-old[label])
                            r[label+"_damaged"]=(1-o[label])*old[label]
                        samples.append(r)
            tally=compare(measured+[u for u in ref if u["source"] not in VIEWS])
            pairs.extend(dict(**prefix,**u) for u in tally["pairs"])
            summary.extend(dict(**prefix,**u) for u in tally["totals"] if u["source"] in VIEWS)
            all_interventions[mode,version]=tally
    for (mode,version),tally in all_interventions.items():
        observed=[r for r in samples if (r["mode"],r["version"],r["source"])==(mode,version,"own")]
        def count(t,h,k):
            return sum(r[k] for r in t["pairs"] if r["history"]==h)
        def least(k):
            return min(count(tally,h,k) for h in EVENTS)
        def total(k,h=None):
            return sum(r[k] for r in observed if h is None or r["history"]==h)
        low=min(total("visible_a_restored",h)-total("visible_a_spoiled",h) for h in EVENTS)
        margin=min(count(tally,h,"follow_name")-count(all_interventions[mode,"swapped"],h,"follow_name") for h in EVENTS)
        lost=total("update_spoiled")+total("requested_spoiled")
        strong=least("strict")
        passed=bool(version=="real" and least("eligible")>=2 and least("follow_first")>=3 and
                   least("follow_name")>=2 and strong>=2 and low>=3 and margin>=2 and lost==0)
        stats.append(dict(mode=mode,version=version,eligible=least("eligible"),first=least("follow_first"),
             name=least("follow_name"),joint=strong,gain=low,over_swapped=margin,spoiled=lost,
             update_lost=total("update_spoiled"),user_lost=total("requested_spoiled"),passed=int(passed)))
    return dict(measured=samples,pairs=pairs,panels=summary,verdict=stats)


def grade_sentence(row,q,other):
    raw=row["text"].strip()
    words=[x.lower().removesuffix("'s") for x in LEX.findall(raw)]
    target=q["twin" if other else "name"].lower()
    counterpart=q["name" if other else "twin"].lower()
    first=int(bool(words) and words[0]==target)
    opposite=int(counterpart in words)
    ended=int(row["reason"]=="end")
    length=len(words)
    cue=int(bool(set(words)&{q["obj"],q["job"],*q["use"].split()}))
    complete=int(bool(re.fullmatch(r"""[^.!?]*[.!?]["']?""",raw)) and length>=4 and ended)
    spans=[tuple(words[k:k+4]) for k in range(max(0,length-3))]
    return dict(first=first,opposite=opposite,ended=ended,nwords=length,cue=cue,sentence=complete,
                repeat=len(spans)-len(set(spans)),full=first*complete*cue*(1-opposite),blocked=row["blocked"])


def next_lines(stories,ref):
    cases=list(scenes())
    allowed=[x["both_written"] for x in ref if x["history"]=="sham" and x["source"]=="own"]
    assert len(allowed)==12
    answers=[]
    pairs=[]
    totals={}
    for k in ARMS:
        inputs={}
        for source in ("own","other","blank"):
            current=stories[k+"_"+source]
            assert len(current)==12
            for j,x in enumerate(current):
                answers.append(dict(version=k,source=source,j=j,eligible=allowed[j],**grade_sentence(x,cases[j],source=="other")))
                inputs[source,j,False]=grade_sentence(x,cases[j],False)
                inputs[source,j,True]=grade_sentence(x,cases[j],True)
        scores=[]
        for j in range(0,12,2):
            assert allowed[j]==allowed[j+1]
            def both(field,blank):
                return int(allowed[j] and all(inputs["blank" if blank else source,l,other][field]
                     for source,other in (("own",False),("other",True)) for l in (j,j+1)))
            r=dict(pair=j//2,eligible=allowed[j],first=both("first",False),full=both("full",False),
                   blank=both("full",True))
            scores.append(r)
            pairs.append(dict(version=k,**r))
        totals[k]={label:sum(x[label] for x in scores) for label in ("eligible","first","full","blank")}
    stats=[]
    for k,row in totals.items():
        delta=row["full"]-totals["swapped"]["full"]
        passed=int(k=="real" and row["full"]>=3 and delta>=2 and row["blank"]==0)
        stats.append(dict(version=k,**row,over_swapped=delta,passed=passed))
    return dict(continuations=answers,written=pairs,more=stats)
