"""Held-out suffix and opening combinations. Examiner and training use only."""
from collections import Counter
from itertools import product
import random
import say_school as w


BANK=16411843


def material(data):
    old={s.casefold() for deck in data.values() for s,*_ in deck}
    known=old.copy()
    counts=Counter()
    forms=[]
    negatives=[[],[]]

    def accept(text,kind):
        s=w.title(text)
        counts[kind+"_all"]+=1
        n=s.casefold()
        if len(s)>47:
            counts[kind+"_long"]+=1
        elif n in known:
            counts[kind+("_old" if n in old else "_repeated")]+=1
        elif not s:
            counts[kind+"_empty"]+=1
        else:
            known.add(n)
            counts[kind+"_kept"]+=1
            return s

    for label,openings,actions in ((1,w.OK,w.YES),(2,w.OLD,w.NO)):
        for p,q,act in product(openings,openings,actions):
            # Two distinct, nonempty courtesy phrases. No answer is mixed
            # with a contrary one. Paired repeats render only once.
            if p and q and p!=q:
                kept=accept(p+q+act+".","yes" if label==1 else "no")
                if kept:
                    forms.append(w.example(kept,label))
    for a,b in ((w.YES,w.NO),(w.NO,w.YES)):
        for opener,action,counter,stop in product(("","please ","okay, "),a,b,(", ",". ",", but "," or ")):
            s=accept(opener+action+stop+counter+".","conflict")
            if s:
                negatives[0].append(w.example(s,-1))
    for s,c,*_ in forms:
        for suffix in ("? ",", really?",", right?"," or wait?"):
            alternative=accept(s[:-1]+suffix.strip(),"question")
            if alternative:
                negatives[1].append(w.example(alternative,-1))
    rng=random.Random(BANK)
    doubt=sum([rng.sample(group,512) for group in negatives],[])
    assert len({s.casefold() for rows in (forms,doubt) for s,*_ in rows})==len(forms)+1024
    return dict(double=forms,doubt=doubt),dict(counts)


def removals(rows):
    # Diagnostic only. The upstream sentence learners received these
    # lines. Omit them when estimating the boundary support projections.
    for label,actions in ((1,w.YES),(2,w.NO)):
        imperatives={a+"." for a in actions}
        starts=sorted({q.split()[0] for q in imperatives})
        for first in starts:
            hide=[i for i,(q,k,*_) in enumerate(rows)
                  if k==label and q.casefold().split()[0]==first]
            target=[i for i in hide if rows[i][0].casefold() in imperatives]
            if target:
                yield first,label,hide,target
