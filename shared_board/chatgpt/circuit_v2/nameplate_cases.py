"""NAMEPLATE. Site supervision in practice only. All conversational exams frozen."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader2_cases as t
import guestword_cases as c
from byname_cases import TRAIN,PANELS,pin,EXPECTED,WAYS
from brocade_verify import pattern
from functools import lru_cache
from collections import Counter
ARMS=("frozen","repeat","vary")
SETS=(*c.SETS,"again")
LR=.001
STEPS=256
assert t.COUNT==STEPS and t.BATCH==32
WHO=("I have a question. Which person has my ~?","Who has got the ~ with them?")
WHERE=("Where do they keep it now?","Which place was that item taken to?")


@lru_cache(None)
def setup(deck,panel,j):
    if deck in c.SETS:return c.setup(deck,panel,j)
    assert deck=="again"
    old=c.setup("new",panel,j^1)
    x=old["lines"][:]
    n=old["first"]
    x[n]=WHO[(j//4)%2].replace("~",old["label"])
    x[n+1]=WHERE[(j//8)%2]
    return dict(old,j=j,lines=x)


def target(q):
    pieces=[w.lower()for w in pattern.findall(q["lines"][q["first"]])]
    word=q["label"].lower()
    assert pieces.count(word)==1
    return pieces.index(word)+1


def lessons(i):
    r=random.Random(277143+181*i)
    for batch in t.samples(i):
        vary=[]
        n=0
        for q,k,j in batch:
            if k in (3,4)and j>0:
                hits=list(pattern.finditer(q))
                w=hits[j-1]
                assert w.group().lower()in t.c.ITEMS
                label=r.choice(TRAIN)
                s=q[:w.start()]+label+q[w.end():]
                assert len(hits)==len(pattern.findall(s))
                assert t.tagged(s,k,label)==(s,k,j)
                q=s
                n+=1
            vary.append((q,k,j))
        assert n==4 and len(vary)==32
        yield batch,tuple(vary)


def deck():return [setup(d,p,j)for d in SETS for p in PANELS for j in range(48)]


def digest():return pin([deck(),SETS,PANELS,EXPECTED,WAYS,WHO,WHERE])


def check():
    assert len(TRAIN)==len(set(TRAIN))==72
    held=set(c.TEST)|set(c.prior.TEST)|set(c.former.TEST)
    assert len(held)==216 and not held&set(TRAIN)
    recent={q["lines"][q["first"]+k]for q in deck()[-240:] for k in range(2)}
    assert len(deck())==960
    for d in SETS:
        for p in PANELS:
            for j in range(48):
                a,b=setup(d,p,j),setup(d,p,j^2)
                n=a["first"]
                assert a["lines"][n:]==b["lines"][n:]and a["lines"][:n]!=b["lines"][:n]
                assert a["roles"]==setup(d,p,j^1)["roles"][::-1]
                assert target(a)>0 and len(a["lines"])==n+4
                assert all(0<len(pattern.findall(q))<=52 and len(q)<=256 for q in a["lines"])
    print(digest(),flush=True)
    for i in (1,2,3):
        x=list(lessons(i))
        assert len(x)==STEPS
        old,changed=(list(v)for v in zip(*x,strict=True))
        words={w.lower()for b in changed for q,k,j in b for w in pattern.findall(q)}
        assert not words&held and set(TRAIN)<=words
        assert not recent&{q for b in old+changed for q,k,j in b}
        assert Counter((k,j)for b in old for q,k,j in b)==Counter((k,j)for b in changed for q,k,j in b)
        print(i,pin(old),pin(changed),len(words),flush=True)


if __name__=="__main__":check()
