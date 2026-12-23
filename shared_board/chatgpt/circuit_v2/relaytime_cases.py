"""RELAYTIME. Keep the words at the policy boundary separate from the answers."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bridgework_cases as b

c=b.c
signature=c.signature
AUTHORS=b.AUTHORS
DEPTH=8
COST=.025
EPOCHS=12
BATCH=60
LR=.008
SEED=496061
PANELS=("common","novel","challenge","retain","location","absent","clear")
KINDS=("job","tool","effect")
W=(1,2,3,4,5,6,7,8)
MASKS=("timed","blind","rotated")
WORDS=tuple(x[0]for x in c.DEVICES)
JOBNAMES=tuple(x[0] for x in c.JOBS)
QUESTION="Who can help? I need the job."
SITES=("on the hill","in town")


def extra():
    for j,(jobs,tools) in enumerate(c.held()):
        a,d=(c.JOBS[x][0]for x in jobs)
        x,y=(c.DEVICES[x][0]for x in tools)
        names=(x,y)
        facts="The {a} has the {x}. The {d} has the {y}."
        ask=c.REQUEST[j%3][1:]
        for holder,where,active in product(range(2),repeat=3):
            w=4*holder+2*where+active
            setup=facts.format(a=a,d=d,x=names[holder],y=names[1-holder])
            setup+=f" The {x} is {SITES[where]}. The {y} is {SITES[1-where]}."
            setup+=f" The device {SITES[active]} works. The device {SITES[1-active]} is broken."
            device=where^active
            targets=((a,d)[holder^device],names[device],c.DEVICES[tools[device]][1])
            for k,q,t in zip(KINDS,ask,targets,strict=True):
                yield "location",j,w,k,setup+" "+q,t
        for w in (0,1):
            # Both ownership orders. Across the 48 scenarios the first owner
            # is right half the time and the first device works half the time.
            setup="A flood is coming. "+facts.format(a=a,d=d,x=names[w],y=names[1-w])
            ok=j%2
            yield "absent",j,w,"clarify",setup+" We need a working device. "+QUESTION,""
            yield "clear",j,w,"job",setup+f" The {names[ok]} works. The {names[1-ok]} is broken. "+QUESTION,(a,d)[w^ok]


def deck():
    rows=list(b.examination())+list(extra())
    assert len(rows)==1632==len(set(r[4]for r in rows))
    assert Counter(p for p,*_ in rows)==dict(common=384,novel=384,retain=96,challenge=96,location=576,absent=48,clear=48)
    for j in range(24):
        for k in KINDS:
            group=[r for r in rows if r[0]=="location"and r[1]==j and r[3]==k]
            assert len(group)==8 and all(Counter(c.words(t[4]))==Counter(c.words(group[0][4]))for t in group)
            assert sorted(Counter(t[5]for t in group).values())==[4,4]
            for w,r in enumerate(group):
                for delta in (1,2,4):
                    assert (r[5]!=group[w^delta][5])==(k=="job"or delta!=4)
    return rows


def practice(h,i):
    course,words,letters=b.previous.contacts(h,i)
    texts=[r[1]for r in course]
    values=[words.index(r[3])for r in course]
    offered={z for r in course for z in r[:3]}|{x for x,_ in b.training(i)}
    assert not offered.intersection(r[4] for r in deck())
    assert len(texts)==2160 and len(words)==131
    return course,words,texts,values


def partition(rows):
    # Hold story turns separate from short answers for scoring and
    # comparing the time allocation. The policy receives no condition ID.
    groups={}
    for n,(p,j,w,k,x,y) in enumerate(rows):
        name=p+("_opening" if y is None else "")
        groups.setdefault(name,[]).append(n)
    return groups


def lengths(net):
    if net.control:return ("gru",)
    return tuple("step"+str(x)for x in W)+MASKS
