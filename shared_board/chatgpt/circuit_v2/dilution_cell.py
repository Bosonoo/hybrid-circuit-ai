"""DILUTION. Holdout construction and score shifts for a frozen writing region."""
from pathlib import Path
import re
from statistics import median
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wholeword_cases import MODELS,ROLES,HELD,SWITCH,fresh_words,ASKS,NOVEL_ASK
from wholeword_course import definitions,signature
from wholeword_cell import SITES
from wholeword_run import CAP,OTHER
from wordtrace_run import Tap

SEED=9103361
SIZE=24
LONG=(8,24,56)
COUNTS=("raw","scale")
REPEATED=("replica","invariant")
ARCHIVE=tuple("fresh_"+role+"_delay" for role in ROLES)+("change","other")
LINES=("Let me think quietly for a little while.",
       "There is still some time before we begin.",
       "We can take a moment to sit here.",
       "I need a short pause to think now.")
COUNT=7
EPS=1e-5


def units(s):
    return re.findall("[A-Za-z]+",s)


def generate(old,practice):
    avoid={w.lower() for block in (practice,*old.values()) for row in block
             for turn in row["turns"] for w in units(turn)}
    avoid.update(w.lower() for s in LINES for w in units(s))
    assert all(len(units(line))==8 for line in LINES)
    people=fresh_words(SIZE*4,SEED,avoid)
    assert len(set(people))==SIZE*4 and not (set(people)&avoid)
    reference=median(len(t) for x in practice for line in x["turns"] if (t:=units(line)))
    out={}
    for width in LONG:
        rows=[]
        for j in range(SIZE):
            name,job,item,new=people[j*4:j*4+4]
            data=dict(name=name.capitalize(),job=job,object=item)
            role=j%3
            secondary=(role+1+(j//3)%2)%3
            if role==0:
                new=new.capitalize()
            intro=HELD[(j//3+j)%len(HELD)].format(**data)
            idle=" ".join([LINES[(j//3+2*j)%len(LINES)]]*(width//8))
            assert len(units(idle))==width
            for branch in range(3):
                history=[intro]
                if branch:
                    history.append(SWITCH[(j//3)%len(SWITCH)][branch-1].format(x=new,r=ROLES[role]))
                history.append(idle)
                for side,f in enumerate((role,secondary)):
                    question=(ASKS[(j+side)%len(ASKS)][f] if (j//3)%2==0
                              else NOVEL_ASK[(j//6+side)%len(NOVEL_ASK)][f])
                    goal=new if branch==1 and side==0 else data[ROLES[f]]
                    turns=history+[question]
                    assert all(0<len(units(s))<=SITES for s in turns)
                    assert sum(units(s).count(goal) for s in turns)==1
                    rows.append(dict(turns=turns,target=goal,alternate=new,field=f,branch=branch,
                                     trial=j,index=side,length=width,style=(j//3)%2))
        assert len(rows)==6*SIZE
        out[str(width)]=rows
    assert len({tuple(r["turns"]) for a in out.values() for r in a})==18*SIZE
    return {**out,**{k:old[k] for k in ARCHIVE}},reference


def decks(root):
    old,practice,seal=definitions(root)
    records,reference=generate(old,practice)
    lock=dict(seed=SEED,episodes=SIZE,prior=signature(seal),reference=reference,
          prompts=signature(records),sizes={k:len(rows) for k,rows in records.items()})
    return records,lock


def shift(values,valid,ref,correct,repeat):
    """One hold logit with an unchanged printed feature for each site.

    Repeating every valid score c times multiplies its unnormalised mass by c.
    The normalised rule divides by cN. Use the simplified expression to avoid
    introducing roundoff to the invariant sham. Never take the log of zero.
    """
    count=valid.sum(2).clamp_min(1).to(values)
    assert ref>0 and repeat>=1
    if correct:
        return values-(count/ref).log()[:,:,None,None]
    if repeat>1:
        return values+values.new_tensor(float(repeat)).log()
    return values


class Measured(Tap):
    def __init__(self,region,ref,method,repeat_line):
        super().__init__(region)
        self.ref=ref
        self.adjust=method in ("scale","invariant")
        self.multiple=COUNT if repeat_line and method in REPEATED else 1

    def receive(self,x,old,view):
        def adjust(layer,items,raw):
            return shift(raw,x.mask,self.ref,self.adjust,self.multiple)
        # Prepend to the same module's tracing hook. The normal tap checks
        # its reconstructed retention bit for bit after running the transition.
        handle=self.net.write.register_forward_hook(adjust,prepend=True)
        try:
            return super().receive(x,old,view)
        finally:
            handle.remove()
