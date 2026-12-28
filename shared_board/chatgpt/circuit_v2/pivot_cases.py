"""PIVOT. Separate clause order, ordinal, topic and requested choice."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlamp_cases as c
import staystitch_cases as changes
from twinlamp_cases import pin

ARMS=("old_line","old_mix","cross_line","cross_mix")
FIRST=4096
# New combinations of opposed commands. Familiar verbs, varied modifiers.
EXTRA=(
    (" Use the first plan. Reject the second plan."," Use the second plan. Reject the first plan."),
    (" Keep the first topic. Ignore the second topic."," Ignore the first topic. Keep the second topic."),
    (" Include the first one. Forget the second one."," Include the second one. Forget the first one."),
    (" Write about the first idea. Leave out the second idea."," Leave out the first idea. Write about the second idea."),
)
PANEL=("standard","flipped","bridge","reserved")
FAMILIES=(c.HELD,c.HELD,EXTRA,EXTRA)


def backwards(end):
    assert end.startswith(" ")and end.endswith(".")and end.count(".")==2
    x,y=end[:-1].split(". ")
    return " "+y+"."+x+"."


def swap(end):
    return end.replace("first","$").replace("second","first").replace("$","second")


@lru_cache(None)
def course(i,mode):
    assert mode in ("old","cross")
    full=c.curriculum(i)
    data=list(full)
    j=FIRST
    for k in range(384):
        suffix=c.CHOOSE[(k//12)%8]
        if mode=="cross"and k//96%2:
            for t in range(4):
                q,u,v=full[j+t]
                end=suffix[t%2]
                assert q.endswith(end)
                data[j+t]=(q[:-len(end)]+backwards(end),u,v)
        j+=4
        if j<len(data)and not data[j][1]:j+=2
    assert j==len(data)==c.N
    return tuple(data)


@lru_cache(None)
def square():
    test=[]
    for group,bank,flip in zip(PANEL,FAMILIES,(False,True,False,True),strict=True):
        for tag,j,line,u,v in c.deck():
            if tag!="syntax":continue
            which=int(line.index(u)>line.index(v))
            tail=c.HELD[j//12][which]
            assert line.endswith(tail)
            new=bank[j//12][which]
            if flip:new=backwards(new)
            test.append((group,j,line[:-len(tail)]+new,u,v))
    assert len(test)==768
    return tuple(test)


@lru_cache(None)
def exam():
    # The standard set already has exactly the original Syntax prompts.
    test=[("standard",*v[1:])if v[0]=="syntax"else v for v in c.deck()]
    test.extend(q for q in square()if q[0]!="standard")
    test.extend(changes.deck())
    assert len(test)==3096
    return tuple(test)


def audit():
    assert all(backwards(backwards(s))==s for pair in c.CHOOSE for s in pair)
    cases=square()
    for form,j,q,a,b in cases[:192]:
        assert ("syntax",j,q,a,b)in c.deck()
    for x,z in zip(cases[::192],c.HELD,strict=True):
        assert x[1]==0 and len(z)==2
    for first in (0,384):
        for j in range(0,192,4):
            for order in (0,2):
                seq=[cases[first+j+order+x]for x in (0,1,192,193)]
                assert len({v[2]for v in seq})==4
                assert all(Counter(v[2].lower().split())==Counter(seq[0][2].lower().split())for v in seq)
                assert seq[0][3:]==seq[2][3:]==seq[3][3:][::-1]==seq[1][3:][::-1]
    for options in (*c.HELD,*EXTRA,*c.CHOOSE):
        a,b=options
        assert b in (swap(a),backwards(swap(a)))
        assert a!=b
    held={q[2]for q in exam()}
    tails={s for pair in (*c.HELD,*EXTRA) for s in (*pair,*map(backwards,pair))}
    used={s for pair in c.CHOOSE for s in (*pair,*map(backwards,pair))}
    assert len(tails)==32 and len(used)==32 and not used&tails
    for i in (1,2,3):
        before=course(i,"old")
        after=course(i,"cross")
        assert sum(q!=r for q,r in zip(before,after))==768
        for (s,u,v),(t,y,z)in zip(before,after,strict=True):
            assert (u,v)==(y,z)and Counter(s.split())==Counter(t.split())and s not in held and t not in held
        assert all(sum(q.endswith(t)for q,u,v in after[FIRST:])==48 for t in used)
        print("PIVOT",i,pin(after))


if __name__=="__main__":
    audit()
    print(pin(exam()))
