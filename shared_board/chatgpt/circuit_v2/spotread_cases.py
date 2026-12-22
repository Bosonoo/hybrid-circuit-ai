"""SPOTREAD. The held messages and examiner never enter the trained circuit as labels."""
from pathlib import Path
import sys
import itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import serialdesk_cases as old

QUESTIONS=(
 ("What did you call the person in the opening?",
  "Which job had I picked out?",
  "What did I want them to have with them?"),
 ("Could you tell me your character's name alone?",
  "In my message, what was their line of work?",
  "Just the thing from my opening request, please."),
 ("Give the first person's name from the page.",
  "Recall that person's profession for me.",
  "Tell me which object I specified earlier."),
 ("Who did you put at the beginning? One name only.",
  "My first instruction gave them what occupation?",
  "Which item did I put into the brief?"))
ROLES=("read","last","plain")
PANELS=tuple(tuple(q[k] for k in ROLES) for q in (old.old.LATER,old.FRESH))+QUESTIONS
SITES=tuple(itertools.product(range(2),range(2),old.FORMS))
MODES=("raw","predicted","opposite","known","familiar")


def lock(trained):
    assert len(set(itertools.chain(*PANELS)))==18
    assert max(map(len,itertools.chain(*PANELS)))<=68
    assert not set(trained)&set(itertools.chain(*PANELS))
    return old.old.signature([old.lock(trained),PANELS,SITES,MODES])


def totals(rows):
    def panel(style,section):
        a=[v for v in rows if v["style"]==style and int(v["q"]>=2)==section]
        n=(48 if section else 24)
        assert len(a)==len(MODES)*n
        raw={(r["j"],r["draw"],r["q"],r["topic"]):r["hit"] for r in a if r["mode"]=="raw"}
        results={}
        for k in MODES:
            v=[w for w in a if w["mode"]==k]
            assert len(v)==n
            def base(t):
                return raw[t["j"],t["draw"],t["q"],t["topic"]]
            results[k]=dict(n=n,available=sum(t["available"] for t in v),
                 hit=sum(t["hit"] for t in v),fixed=sum(t["hit"]>base(t) for t in v),
                 spoiled=sum(t["hit"]<base(t) for t in v),
                 hurt_request=sum(t["topic"]!=0 and t["hit"]<base(t) for t in v),
                 present=sum(t["present"] for t in v if not t["topic"]),
                 names=sum(t["hit"] and t["present"] for t in v if not t["topic"]),
                 job=sum(t["hit"] for t in v if t["topic"]==1),
                 item=sum(t["hit"] for t in v if t["topic"]==2))
        return results
    group={}
    for style in old.FORMS:
        orig,new=panel(style,0),panel(style,1)
        x=new["predicted"]
        passed=int(x["hit"]>=new["raw"]["hit"]+3 and x["present"]>0 and
               4*x["names"]>=3*x["present"] and x["hurt_request"]+orig["predicted"]["spoiled"]<=1)
        group[style]=dict(earlier=orig,hold=new,passed=passed)
    return group
