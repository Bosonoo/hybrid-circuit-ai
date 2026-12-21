"""NEXTLINE. Restrict the mechanical story credit. No intervention or text release."""
import re
import sys
import argparse
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))

import inkwell_cases as task
from schoolbook import read,digest,OPEN,NEXT,skeleton,evidence
from selfname_cases import LEX,origin,sentence,grade,signature
from autograph_course import JOBS,ITEMS
from autograph_cases import CHALLENGE,rows,kind,CONDITIONS
ROLES=set(JOBS)|{r[0] for r in CHALLENGE}|set("artist actor engineer coach shepherd seamstress singer dancer porter policeman explorer merchant lawyer".split())
PROPS=set(ITEMS)|{r[1] for r in CHALLENGE}|set("umbrella apple pocket watch purse notebook locket gift letter parcel rope basket ribbon paper jewel".split())
# These finite lexical tests are intentionally conservative. A line can move
# the plot without any of these words and a matching verb can be accidental.
DO={
    "find":("found","came across","discovered","noticed","appeared","spotted","saw","picked up"),
    "hold":("held","kept","carried","had a","had an","put","laid","set down"),
    "seek":("in search of","looked for","searched","went looking"),
    "ask":("came to ask","asked","inquired","called out","said","told","replied","whispered"),
    "travel":("took","went","returned","hurried","walked","ran","left","passed","set out","followed"),
    "wrap":("wrapped","packed","tied","opened","unwrapped","unlocked"),
    "give":("gave","handed","passed on","offered","showed","sent","delivered"),
    "wait":("waited","stopped","paused"),
    "act":("tried","used","built","fixed","played","drew","wrote","picked","read","made","hid")}
THINK={"resolve":("was determined","decided","resolved","planned","wanted","did not want"),
       "realise":("knew","thought","realised","realized","remembered","wondered","understood"),
       "react":("had never seen","was curious","was surprised","was puzzled","smiled","gasped")}
ALL=dict(**DO,**THINK)
PATTERNS={k:re.compile(r"\b(?:"+"|".join(map(re.escape,v))+r")\b") for k,v in ALL.items()}


def keys(t):
    return [w.lower().removesuffix("'s") for w in LEX.findall(t)]


def verbs(s):
    # Use the first recognised main action only. Do not credit a phrase
    # such as 'asked who had lost it' as a second change of possession.
    candidates=[]
    for j,(k,pat) in enumerate(PATTERNS.items()):
        hit=pat.search(s)
        if hit:
            candidates.append((hit.start(),j,k))
    return min(candidates)[2] if candidates else "other"


def inspect(first,second,q,who,ok):
    a,b=keys(first),keys(second)
    t,u=" ".join(a)," ".join(b)
    old,new=verbs(t),verbs(u)
    recent=bool(a and b and a==b)
    words=set(a+b)-{who.lower()}
    role=q["job"] in words
    obj=q["item"] in words
    wrong_role=bool((words&ROLES)-{q["job"]})
    wrong_prop=bool((words&PROPS)-{q["item"]})
    # 'watch' as an object is ambiguous. Count it against a requested
    # watchmaker if the model truncated the job into this different word.
    tokens_ok=bool(who and b and b[0]==who.lower() and sentence(second))
    novel=bool(tokens_ok and not recent and old!=new and new!="other")
    exact_open=skeleton(first,OPEN)
    form=skeleton(second,OPEN)
    exercise=skeleton(second,NEXT)
    offered=bool(ok and novel and role and obj and not (wrong_role or wrong_prop))
    published=int(form or exercise)
    return dict(open_hash=signature(first),line_hash=signature(second),score=int(ok),
        lexical=int(tokens_ok),same=int(bool(a) and first.strip()==second.strip()),word_copy=int(recent),
        role=int(role),item=int(obj),
        contrary_job=int(wrong_role),contrary_item=int(wrong_prop),old=old,new=new,
        new_action=int(novel),old_form=exact_open,sentence_form=form,continuation_form=exercise,
        rehearsed=published,valid_form=int(ok and published),
        repeat_activity=int(new==old and old!="other"),
        varied=int(offered),external=int(offered and new in DO),
        mental=int(offered and new in THINK),external_fresh=int(offered and new in DO and not published),
        exact_repeated=int(bool(ok and recent)),preserved=int(ok and role and obj and not
                    (wrong_role or wrong_prop)))


def desk(p,actor,i):
    settings=read(p/"settings.json")
    assert settings["protocol"]==task.lock() and settings["actor"]==actor and settings["seed"]==i
    checks=read(p/"result.json")
    assert checks["config"]==digest(p/"settings.json")
    assert len(checks["checks"])==12
    again=p/"restart.json"
    if again.exists():
        assert read(again)==dict(checks,restored=1)
    for j in task.VISITS:
        cfg=task.row(j,0)
        f=p/("pair"+str(j)+".json")
        assert digest(f)==checks["checks"][j]
        result=read(f)
        assert signature(settings)==result["config"]
        src=f.with_suffix(".private")
        assert digest(src)==result["text"]
        t=read(src)
        make=lambda d:t[str(d)+"_intro_own"]
        names=[task.author(cfg,make(d)["text"],make(d)["receipt"]) for d in task.SAMPLES]
        for label,r in t.items():
            assert r["receipt"]==result["segments"][label]
            assert r["receipt"]["output"]==sha256(r["text"].encode("ascii")).hexdigest()
        for d in task.SAMPLES:
            for v in task.BRANCH:
                turn=t.get(str(d)+"_write_"+v)
                ok=0
                second=""
                if turn:
                    second=turn["text"]
                    ok,_=task.score("write",cfg,second,turn["receipt"],names[d],names[1-d])
                yield dict(actor=actor,seed=i,mode=cfg["mode"],j=j,draw=d,arm=v,
                     available=int(bool(turn)),opening=int(bool(names[d])),source=digest(f),
                     **inspect(make(d)["text"],second,cfg,names[d],ok))


def textonly(h,a,i,k,panel):
    tape,data,doc,cfg=evidence(h,a,i,k,panel)
    items=rows(panel)
    for r in data["trials"]:
        j,d=r["j"],r["draw"]
        one=tape[str(d)]
        other=tape[str(1-d)]
        q=items[j]
        msg=one["opening"][j]
        who=origin(kind(panel),q,msg)
        peer=origin(kind(panel),q,other["opening"][j])
        answer=one["continue"][j]
        ok=grade(q,"line",answer,who,peer)["exact"]
        assert ok==r["line"]
        yield dict(actor=a,seed=i,mode=kind(panel),j=j,draw=d,arm=k,
               available=1,opening=int(bool(who)),source=doc["proof"],
               **inspect(msg["text"],answer["text"],q,who,ok))


def all_rows(h):
    for i in task.SEEDS:
        for a in task.ACTORS:
            for label in ("inkwell","inkwellr"):
                p=h/("v2"+label+a+str(i))
                if (p/"result.json").is_file():
                    for r in desk(p,a,i):
                        yield dict(study=label,**r)
            for k in CONDITIONS:
                for panel in ("word","begin"):
                    p=h/("v2autographread"+k+a+str(i))
                    if (p/(panel+".json")).is_file():
                        for r in textonly(h,a,i,k,panel):
                            yield dict(study="autograph",**r)


def summarize(records):
    parts=defaultdict(list)
    for r in records:
        key=("study","actor","seed","mode","arm")
        parts[tuple(r[k] for k in key)].append(r)
    totals=[]
    for labels,group in parts.items():
        summary=dict(zip(key,labels))
        wanted=24 if summary["study"]=="autograph" else 12
        assert len({(x["j"],x["draw"]) for x in group})==len(group)==wanted
        counts={k:sum(x[k] for x in group) for k,v in group[0].items()
                if k not in ("seed","j","draw") and isinstance(v,int)}
        assert counts["varied"]==counts["external"]+counts["mental"]
        assert counts["varied"]<=counts["preserved"]<=counts["score"]
        pilot=int(summary["mode"]=="sentence" and summary["study"]!="autograph"
                   and counts["varied"]>=6 and counts["external_fresh"]>=2)
        totals.append(dict(**summary,total=wanted,**counts,signal=pilot))
    return totals


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    args=parser.parse_args()
    data=list(all_rows(args.h))
    sums=summarize(data)
    print(len(data),len(sums),signature(data),signature(sums))
    for x in sums:
        if x["arm"]=="own":
            print(*(x[k] for k in ("study","actor","seed","mode","score","exact_repeated",
                                    "valid_form","varied","external","mental","external_fresh","signal")))
