"""RELAYTIMER. Same question and words on each route, labels only in the examiner."""
from collections import Counter
from itertools import product
import random
import relaytime_cases as parent
import incharacter_cases as c
from incharacter_lesson import pair_source
from towline_cases import clauses

SEED=739361
SITES=("hill","town","village","river")
HELD=((0,1),(2,3))
KINDS=parent.KINDS
STYLES=("familiar","account","question","both")
ARMS=("before","fixed","timed","blind","gru")
BATCH=36
EPOCHS=8
SIZE=6480
STEPS=SIZE*EPOCHS//BATCH
LR=.006
GATE=.008
PENALTY=.025
SIGN=c.signature
FORMS=(
 ("The {a} has the {x}. The {b} has the {y}.",
  "The {u} is at the {s}. The {v} is at the {t}.",
  "The signal from the {good} works. The signal from the {bad} is broken.",
  "Here is the {l}. Here is the {r}."),
 ("The {a} owns the {x}. The {b} owns the {y}.",
  "The {u} is in the {s}. The {v} is in the {t}.",
  "The warning from the {bad} has failed. The warning from the {good} works.",
  "Remember the {l}. Remember the {r}."),
 ("The {a} carries the {x}. The {b} carries the {y}.",
  "At the {t} is the {v}. At the {s} is the {u}.",
  "Only the signal from the {good} works. The signal from the {bad} is broken.",
  "We know the {l}. We know the {r}."))
CHANGED=(
 "With the {b} is the {y}. With the {a} is the {x}.",
 "The {s} is where the {u} is. The {t} is where the {v} is.",
 "There is a broken warning from the {bad}. A warning from the {good} still works.",
 "Consider the {r}. Consider the {l}.")


def group(jobs,tools,sites,style,ask):
    a,b=[c.JOBS[q][0]for q in jobs]
    tool=[c.DEVICES[q][0]for q in tools]
    site=[SITES[q]for q in sites]
    u,v=tool
    script=" ".join(style)
    check={}
    for holder,where,working,via in product((0,1),repeat=4):
        world=holder*4+where*2+working
        yes,no=(site,tool)if via else (tool,site)
        use=working^where if via else working
        answers=((a,b)[holder^use],tool[use],c.DEVICES[tools[use]][1])
        msg=script.format(a=a,b=b,x=tool[holder],y=tool[1-holder],u=u,v=v,
                    s=site[where],t=site[1-where],good=yes[working],bad=yes[1-working],l=no[0],r=no[1])
        for kind,q,answer in zip(KINDS,ask,answers,strict=True):
            prompt=msg+" "+q
            terms=clauses(prompt)
            assert len(terms)<=10 and terms
            same=Counter(k for sentence in terms for k in sentence),len(terms)
            assert check.setdefault(kind,same)==same
            yield world,via,kind,prompt,answer


def practice(h,i):
    _,words,texts,wanted=parent.practice(h,i)
    basic=list(zip(texts,wanted,strict=True))
    assert len(basic)==2160 and set(SITES)<=set(words)
    g=random.Random(SEED+i)
    for j in range(90):
        jobs,tools=pair_source(g)
        sites=(g.randrange(2),2+g.randrange(2))
        if g.randrange(2):sites=sites[::-1]
        assert tuple(sorted(sites))not in HELD
        group_rows=group(jobs,tools,sites,g.choice(FORMS),g.choice(c.REQUEST)[1:])
        for world,route,kind,prompt,answer in group_rows:
            basic.append((prompt,words.index(answer)))
    assert len(basic)==SIZE
    return words,basic


def assessments():
    for panel in STYLES:
        for j,(jobs,tools)in enumerate(c.held()):
            style=CHANGED if panel in ("account","both")else FORMS[j%3]
            ask=c.FRESH_ASK[1:]if panel in ("question","both")else c.REQUEST[(j//3)%3][1:]
            for world,route,kind,prompt,answer in group(jobs,tools,HELD[j%2],style,ask):
                yield panel,j,world,route,kind,prompt,answer
    for p,j,w,k,prompt,answer in parent.deck():
        if p in ("common","novel","challenge","location")and k in KINDS and answer:
            yield p,j,w,-1,k,prompt,answer


def data(h,i):
    words,train=practice(h,i)
    deck=list(assessments())
    assert len(deck)==5856
    assert len(set(x[-2]for x in deck))==len(deck)
    assert not set(x[0]for x in train)&set(z[-2]for z in deck)
    assert Counter(x[0]for x in deck)==dict(common=288,novel=288,challenge=96,location=576,
                                         **{k:1152 for k in STYLES})
    assert all(k in words for *_,k in deck)
    assert all(j//3==t//3 for jobs,tools in c.held()for j in jobs for t in tools)
    return words,train,deck


def orders(i):
    g=random.Random(SEED+300+i)
    for _ in range(EPOCHS):
        index=list(range(SIZE))
        g.shuffle(index)
        for j in range(0,SIZE,BATCH):yield index[j:j+BATCH]
