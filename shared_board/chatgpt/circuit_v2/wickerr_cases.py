"""One prespecified WICKER revision. Same worlds, same order, different placement of the status cue."""
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wicker_cases as w
from wicker_cases import pulse,prepare,words,sha,stamp,target,WIDTH
f=w.f
c=w.c
SEED=w.SEED
TESTS=(*w.TESTS,"qualifier","negated")
ARMS=("links","pool","gru","window","pooled")
COURSE=("fixed","varied")
AUX=1703917
GOOD=("certainly works","definitely works","works well","is certainly ready","is clearly fine",
      "is now ready","is ready now","already works","is fine today","is quite ready")
BAD=("is completely broken","has already failed","has failed again","is badly broken",
     "has just failed","is broken today","is plainly broken","is broken","has failed")
QUALIFIER=(
   "The {good} indeed works. The {bad} has failed.",
   "The {bad} is broken. The {good} actually works.",
   "The {good} is fully ready. The {bad} has failed.",
   "The {bad} has failed. The {good} is truly fine.")
NEGATED=(
   "The {bad} no longer works. The {good} works.",
   "The {good} is ready. The {bad} is not ready.",
   "The {bad} is not fine. The {good} is fine.",
   "The {good} is working. The {bad} is not working.")


def deck(i,course):
    assert course in COURSE
    if course=="fixed":
        yield from w.deck(i)
        return
    r=random.Random(SEED+i)
    other=random.Random(AUX+i)
    for step,old in enumerate(w.deck(i)):
        who=other.sample(range(4),2)
        rows=[]
        for k in range(4):
            jobs,tools=f.original.pair_source(r)
            shape=r.choice(f.FORMS)
            if k>=2:shape=(shape[0],r.choice(w.EXTRA),shape[2])
            q=r.choice(f.ASKS)[(step+k)%4]
            good="The {good} "+other.choice(GOOD)+"."
            bad="The {bad} "+other.choice(BAD)+"."
            line=" ".join(other.sample([good,bad],2))
            assert line not in QUALIFIER+NEGATED and line not in [x[-1]for x in (*f.FORMS,*f.RESERVE,*c.UNSEEN)]
            changed=(shape[0],shape[1],line)if k in who else shape
            quartet=[]
            for a,b in c.DIRECTIONS:
                initial=c.descriptions(jobs,tools,a,b,shape)
                new=c.descriptions(jobs,tools,a,b,changed)
                gold=target(initial)
                assert target(new)==gold
                quartet.append(((initial["setup"]+" "+q,gold),(new["setup"]+" "+q,gold)))
            assert len({tuple(sorted(words(z[1][0])))for z in quartet})==1
            rows.extend(quartet)
        r.shuffle(rows)
        assert [x for x,y in rows]==old and sum(x!=y for x,y in rows)==8
        yield [y for x,y in rows]


def held(panel):
    if panel in w.TESTS:
        yield from w.held(panel)
        return
    assert panel in TESTS
    status=QUALIFIER if panel=="qualifier"else NEGATED
    for j,(jobs,tools)in enumerate(c.held()):
        opening,ownership,_=c.SETUP[j%4]
        shape=(opening,ownership,status[(j//4+j)%4])
        batch=[]
        for d,(a,b)in enumerate(c.DIRECTIONS):
            z=c.descriptions(jobs,tools,a,b,shape)
            base=f.scene("common",j,d)
            assert target(z)==target(base)
            for question in base["ask"]:batch.append((z["setup"]+" "+question,target(z)))
        for q in range(4):
            assert len({tuple(sorted(words(s)))for s,_ in batch[q::4]})==1
        yield batch
