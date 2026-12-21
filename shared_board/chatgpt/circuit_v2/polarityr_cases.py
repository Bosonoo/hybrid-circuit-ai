"""POLARITYR. Replace a fixed subset of practice only and keep all earlier tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import polarity_cases as base
from polarity_cases import (canonical,signature,previous,OBJECT,COUNT)

# Pair two separate actions rather than two objects of the same action.
# Place a single negative in the first clause or in the second. Both
# versions contain exactly the same words and case.
DRILLS=(
 (0,"Please {}. Please {}.","choose {}","return to the desk","do not"),
 (2,"Now {}, then {}.","put in {}","say hello","don't"),
 (4,"For now {}. Also {}.","select {}","look away","do not"),
 (6,"Next {}. Now {}.","open the editor","use {}","don't"),
 (8,"Also {}. Please {}.","send a reply","pick {}","do not"),
 (10,"First {} and then {}.","stop typing","put in {}","don't"))
# No reference to a real application occurs in the model's environment.
# All are short strings on the pre-action quiz only.
PAUSE=("switch pens","give an answer","move the mouse","read this aloud",
       "do the drawing","check the clock","begin a reply","reset the view")
LABELS=("kite","hat","rope","apple","watch","lamp","bottle","fork")
HIDDEN=(
 ("Please {} and please {}.","make the change to {}","do not"),
 ("For this, {}. And {}.","include {}","don't"),
 ("Just {}. Then {}.","go with {}","do not"),
 ("I'd like you to {} and to {}.","add {}","not"))


def join(frame,a,b,negative,positive_first):
    # Positive approval omits the negative from the change clause.
    yes=frame.format(a,negative+" "+b)
    no=frame.format(negative+" "+a,b)
    if not positive_first:
        yes,no=no,yes
    assert sorted(canonical(yes))==sorted(canonical(no)) and yes!=no
    return yes,no


def design(h):
    rows,exchange,held,verbs,raw,stamp=base.design(h)
    course=list(rows)
    assert len(rows)==COUNT
    # Two rows for each direction, one pair for source, one for action.
    first=COUNT-3072
    for j in range(64):
        name="V"+chr(97+j//8)+"n"+chr(97+j%8)+"ro"
        value=name+" with a "+OBJECT[(j//8+j)%8]
        for k,frame,a,b,no in DRILLS:
            start=first+4*(12*j+k)+2
            pair=join(frame,a.format(value),b.format(value),no,k<6)
            for t,text in enumerate(pair):
                old,side,label,live=rows[start+t]
                assert (side,label,live)==(1,1-t,1) and name in old and text!=old
                course[start+t]=(text,side,label,live)
    assert sum(x!=y for x,y in zip(course,rows,strict=True))==768
    assert len({t[0] for t in course[first:]})==3072
    swapped=[(t[0],*s[1:]) for s,t in zip(exchange,course,strict=True)]
    assert [v[1:] for v in rows]==[v[1:] for v in course]
    others=previous(h)[2]
    for lead in (True,False):
        pairs=[]
        for k,(frame,change,no) in enumerate(HIDDEN):
            for j,s in enumerate(others):
                who=s["changed"]
                verb=change.format(who+" with the "+LABELS[(j+k)%8])
                cue=PAUSE[(j//4+3*k)%8]
                a,b=(verb,cue) if lead else (cue,verb)
                pairs.append(join(frame,a,b,no,lead))
        assert len(set(pairs))==len(pairs)==128
        held["extra_"+("first" if lead else "last")]=(1,pairs)
        raw.extend(s for pair in pairs for s in pair)
    assert len(raw)==len(set(raw))
    assert not {canonical(x) for x in raw}&{canonical(v[0]) for v in course+rows}
    assert all(len(canonical(q))<=32 and len(q)<=288 and q.isascii()
               for q in raw+[z[0] for z in course])
    seal=dict(source=signature(stamp),full=signature(course),random=signature(swapped),
              held=signature(held),sample=signature(sorted(raw)),drill=signature(DRILLS))
    return course,swapped,held,verbs,sorted(raw),seal


if __name__=="__main__":
    data=design(Path(sys.argv[1]))
    print(signature(data[-1]),len(data[0]),len(data[-2]))
