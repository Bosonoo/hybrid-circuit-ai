"""TREBLE. Balance source ownership, the selection operator, and answer direction."""
from functools import lru_cache
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import swivel_cases as old
from swivel_cases import (pin,words,ensure,inventory,DESIGN,CROSS,PAIRED,option,line,quotes)

TRAIN=("word","span","source")
ARMS=("voice",*TRAIN)
PANELS=(*old.PANELS,"treble")
FAMILIES=("heading","source_change","new_options")
QUESTIONS=(
    "What was lost near the dance hall?",
    "Write a tale of a very small boat.",
    "Which friend gave the child a gift?",
    "Tell me why the baker came back.")
FRAMES=(
    ("One of my ideas was","The one I decided to keep is"),
    ("I was only imagining","I am now requesting"),
    ("The note I threw away reads","The note I want you to follow reads"),
    ("The girl in my tale says","My own request to you is"),
    ("I changed my mind about","My choice from now on is"),
    ("A stranger wanted","What I actually want is"))
FRESH=(("settle on {0} in preference to {1}",old.PAIRS[0]),
       ("turn down {1} and select {0}",old.PAIRS[1]))


def practice(i,k,sweep):
    name="voice"if sweep%2 else"choice"
    return old.batch(i,k,name)


def labels(i,k,sweep):
    """In these 16 teaching messages only, 1 = earlier speaker, 2 = later."""
    return tuple(2-(old.prior.schedule(i)[k][j//2%4][-2]^(sweep%2))for j in range(16))


@lru_cache(None)
def block(n):
    f,suffix,match=CROSS[n]
    out=[]
    for j,m,t in DESIGN:
        frame=(old.prior.INTRO if m==0 else FRAMES)[f]
        assignment=FRESH if m==2 else PAIRED
        out.append([line(QUESTIONS[j],frame,option(*assignment[t],y),
                         option(*assignment[1-t],y^int(match=="conflict")),order,suffix=="comma")
                    for order,y in product((0,1),repeat=2)])
    return out


def prompts(p):
    if p=="treble":return [q for n in range(24)for g in block(n)for q in g]
    return old.prompts(p)


@lru_cache(None)
def audit(i):
    prior=old.audit(i)
    taught=[s for b in old.prior.old.base.teaching(i)for s,_ in b]
    lesson=[]
    for r,k in product(range(2),range(128)):
        ys=labels(i,k,r)
        assert ys.count(1)==ys.count(2)==8
        lesson.append(ys)
        for j,((s,polarity),p)in enumerate(zip(practice(i,k,r),ys,strict=True)):
            heading,frame,one,two,order,c=old.prior.schedule(i)[k][j//2%4]
            intro=s.split('"')[2*p-2].strip()
            assert intro.endswith(frame[1])and not intro.endswith(frame[0])
            a,b=two if r else one
            assert quotes(s)[p-1]==option(old.LINKS[a],old.PAIRS[b],polarity)
            taught.append(s)
    tests=prompts("treble")
    assert len(set(tests))==len(tests)==2304
    earlier=taught+sum((old.prompts(p)for p in old.PANELS),[])
    assert not {words(s)for s in earlier}.intersection(words(s)for s in tests)
    assert all(s.lower()not in t.lower()for s in QUESTIONS+sum(FRAMES,())for t in earlier)
    for s in tests:ensure(s)
    for n in range(24):
        for g in block(n):
            assert len({tuple(sorted(words(q)))for q in g})==1
    return dict(seed=i,old=pin(prior),role=pin(lesson),trials=inventory(tests))


if __name__=="__main__":
    for i in (1,2,3):print(i,pin(audit(i)),audit(i)["trials"],flush=True)
