"""R3FR. Fresh speaker tests plus an extra style and casing check."""
import argparse
import csv
import json
from pathlib import Path
import random
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from timed_current import Timed, Scoped, trained, restore, CODE, OUT
from feedback_test import (measure, CFB, check_pair, weights, instructions, verdict, signature, panel,
                           settings, Lines, visit, Player, save, FIRST, EDIT, NEW, OLD,
                           PEOPLE, ROLES, TRAIN, CHANGE, INTRO, load_competition)

SALTS=(145007,197371,56417,624731,989653,539203)
WORDS=(
    "Here is my {}, {}.", "I'd like you to know my {} as {}.",
    "When I mention my {}, I mean {}.", "My {} uses the name {}.",
    "Remember this name for my {}, {}.", "This is my {} named {}.",
    "I know my {} as {}.", "Do you know my {}? It's {}.",
)
FIX=(
    "Let's call my {} {}.", "I want to update the name of my {} to {}.",
    "I've renamed my {} {}.", "Switch my {}'s name to {} now.",
    "Oops, I call my {} {}.", "A correction for my {}. It's {}.",
    "Change what you call my {} to {}.", "I think you should call my {} {} from now on.",
)
ASK=(
    "Do you remember who my {} is?", "I need my {}'s name again.",
    "Just remind me of my {}'s name.", "What did I tell you to call my {}?",
    "What name was it for my {}?", "Mind telling me the name of my {}?",
    "I'm trying to remember the name of my {}.", "How should we address my {}?",
)
assert not set(WORDS+FIX)&set(FIRST+EDIT+INTRO+CHANGE)
assert not set(ASK)&set(TRAIN+NEW+OLD)


def pressure(seed, lower):
    r=random.Random(seed)
    stories=[]
    for j in range(64):
        role,absent=r.sample(ROLES,2)
        x,y=r.sample(PEOPLE[24:],2)
        q,p,w=r.sample(ASK,3)
        a,b=[f"{role}'s name is {z}." for z in (x,y)]
        stories.append([
            (WORDS[j%8].format(role,x.lower() if lower else x),"Okay, your "+a,"intro",0),
            (q.format(role),"Your "+a,"first",1),
            (FIX[j//8].format(role,y.lower() if lower else y),"Okay, your "+b,"edit",0),
            (w.format(absent),"I don't know.","missing",0),
            ("Thank you.","You are welcome.","social",0),
            (p.format(role),"Your "+b,"recall",3)])
    return stories


def inspect(model,group,raw):
    extra={}
    hook=None if raw else Lines(group)
    def collect(replies,caps):
        extra["sentences"]=replies
        extra["limits"]=caps
        insensitive={}
        for i,(_,_,kind,_) in enumerate(group[0]):
            insensitive[kind]=sum(1 for k,story in enumerate(group)
                if not caps[k][i] and replies[k][i].lower()==story[i][1].lower())
        extra["casefold"]=insensitive
    out=visit(Player(model,len(group)),group,hook=hook,collect=collect)
    if hook is not None:
        extra["choices"]=hook.codes
    return {**out,**extra}


def verify(seed):
    check_pair(seed,CODE)
    data=[]
    for f in "CG":
        word,fit=[json.loads((OUT/CODE/(f+str(seed)+"_"+part+".json")).read_text())
                  for part in ("word","fit")]
        assert word["final"]==fit["selector"] and fit["updates"]==1500
        assert word["steps"]==1000 and word["batch"]==8
        data.append(word)
    assert data[0]["training"]==data[1]["training"]
    assert abs(data[0]["parameters"]/data[1]["parameters"]-1)<.01


@torch.inference_mode()
def evaluate(seed,dev):
    verify(seed)
    shared=weights(seed)
    three,meta=settings(SALTS[:3])
    extra=panel(SALTS[3])
    added={"instructions":instructions(SALTS[4]),"pressure":pressure(SALTS[5],False),
           "lower":pressure(SALTS[5],True)}
    out=dict(seed=seed,meta=meta,salts=SALTS,signatures=[signature(x) for x in [extra,*added.values()]])
    def check(key,net):
        raw=key=="A"
        row=measure(net,three,extra,raw)
        for name,exam in added.items():
            row[name]=inspect(net,exam,raw)
        out[key]=row
        if not raw:
            row["grade"]=verdict(row,out["A"],out[key[0]+"X"])
        save(f"results/{CODE}/test_{seed}.json",out)
        print(seed,key,"recorded",flush=True)
    check("A",CFB(shared,dev))
    for f in "CG":
        tag=f+str(seed)
        new=restore(tag,dev)
        check(f+"X",Scoped(shared,dev,load_competition(seed,f,dev)))
        check(f+"T",Scoped(shared,dev,new))
        check(f+"F",Timed(shared,dev,new,trained(tag,dev)))


def rebuild():
    folder=OUT/CODE
    outcomes,extra=[],[]
    proof=None
    for s in (1,2,3):
        verify(s)
        d=json.loads((folder/f"test_{s}.json").read_text())
        assert tuple(d["salts"])==SALTS
        if proof is None:
            proof=d["meta"],d["signatures"]
        assert proof==(d["meta"],d["signatures"])
        groups=[instructions(SALTS[4]),pressure(SALTS[5],False),pressure(SALTS[5],True)]
        assert d["signatures"][1:]==[signature(x) for x in groups]
        for arm in ("A","CX","CT","CF","GX","GT","GF"):
            unit=d[arm]
            if arm!="A":
                assert unit["grade"]==verdict(unit,d["A"],d[arm[0]+"X"])
            grade=unit.get("grade",{})
            for name,exam in zip(("instructions","pressure","lower"),groups,strict=True):
                q=unit[name]
                codes=[]
                for letters,caps,story in zip(q["sentences"],q["limits"],exam,strict=True):
                    bits=[int(a==u[1] and not b) for a,b,u in zip(letters,caps,story,strict=True)]
                    codes.append("".join(map(str,bits)))
                assert codes==q["outcomes"]
                values=q["percent"]
                good=all(values[k]>=v for k,v in dict(first=80,edit=80,recall=80,missing=90).items())
                extra.append(dict(model=arm,seed=s,study=name,**values,passed=int(good),
                                  folded_recall=q["casefold"]["recall"]))
            for n in ("five","mixed","two","extra","instructions","pressure","lower"):
                q=unit[n]
                bits="".join(q["outcomes"])
                assert len(q["outcomes"])==64 and [bits.count("1"),len(bits)]==q["counts"]["all"]
            x,y,z,q,r=[unit[k]["percent"] for k in ("five","mixed","two","extra","instructions")]
            outcomes.append(dict(model=arm,seed=s,first=r["first"],edit=r["edit"],recall=r["recall"],
                            missing=r["missing"],intro=r["intro"],all_new=r["all"],late=x["late"],
                            names=x["name"],draw=x["draw"],lamp=x["lamp"],count=x["count"],cup=x["cup"],
                            unknown=x["unknown"],mixed=y["known"],mixed_unknown=y["unknown"],
                            mixed_memory=y["memory"],ordinary=z["ordinary"],reworded=z["new_words"],
                            blank=z["blank"],stale=unit["two"]["stale"],independent=q["novel"],
                            refusal=q["refuse"],correction=q["recheck"],gain=grade.get("gain",""),
                            base=int(grade["passed"]) if grade else "",r3l=int(grade["ok"]) if grade else "",
                            primary=int(grade["primary"]) if grade else ""))
    for file,v in [("per_panel.csv",outcomes),("additional.csv",extra)]:
        with (folder/file).open("w",encoding="utf-8",newline="") as stream:
            out=csv.DictWriter(stream,fieldnames=list(v[0]),lineterminator="\n")
            out.writeheader()
            out.writerows(v)
    print("checked",len(outcomes),len(extra))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--report",action="store_true")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--seed",nargs="+",type=int,default=[1,2,3])
    op=cli.parse_args()
    torch.set_num_threads(1)
    if op.report:
        rebuild()
    else:
        for s in op.seed:
            evaluate(s,op.device)
