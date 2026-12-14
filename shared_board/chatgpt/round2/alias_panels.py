"""Model-blind H1 stories. No training code imports these materials."""
from collections import Counter
import itertools
import numpy as np
from lessons import words,Q
from alias_practice import LINK,QUERY,ACTION
from scenes import COLOURS,scene
from refer_panels import coin

N = 192
TEST = (
    ("Here {x} stands for {y}.","Read the word {x} as {y}.",
     "I'd like {x} to mean {y}.","In our game {x} means {y}.",
     "What I mean by {x} is {y}.","{y} is what I mean when I say {x}.",
     "I say {x} instead of {y}.","Another name for {y} is {x}."),
    ("Which colour did I call {x}?","Tell me which colour {x} means.",
     "Do you know the colour for {x}?","What colour does the word {x} stand for?",
     "I said {x}. Which colour is that?","Remind me what colour {x} is."),
    ("Please go to the spot called {x}.","Move over to {x}.",
     "Touch the one named {x}.","Please point to {x}.",
     "Can you reach {x}?","Go to the spot I call {x}."),
)
DEPTH = dict(D=3,W=3,S=6,N=9,U=6)


def vocabulary(d,c):
    known = set(c.inp)
    known.update(v.lower() for v in d["novel"])
    known.update(w.lower() for v in d["values"] for w in v)
    known.update(w.lower() for w in c.pool)
    return known


def stories(panel,seed,d,c,salt=831091,reserve=TEST):
    rng = np.random.default_rng([salt,ord(panel),seed])
    h = DEPTH[panel]
    shown = reserve if panel=="W" else (LINK,QUERY,ACTION)
    order = list(itertools.permutations(range(3),2))*(N//6)
    rng.shuffle(order)
    used = vocabulary(d,c)
    choose = lambda x:x[rng.integers(len(x))]
    def unique():
        while True:
            name = coin(rng)
            if name not in used:
                used.add(name)
                return name.capitalize()
    rows,answer,proof = [None]*(2*N),np.empty(2*N,np.int64),[]
    for i,(a,b) in enumerate(order):
        paths = [[unique() for _ in range(h)]+[v] for v in COLOURS]
        pairs = [(r[k],r[k+1]) for r in paths for k in range(h)]
        rng.shuffle(pairs)
        j = rng.integers(1,h-1)
        left,right = paths[a][j],paths[b][j]
        middle = {left:paths[b][j+1],right:paths[a][j+1]}
        templates = [choose(shown[0]) for _ in pairs]
        name = paths[a][0] if panel!="U" else unique()
        queries = [choose(t).format(x=name) for t in shown[1:]]
        for side in (0,1):
            targets = {x:middle.get(x,y) if side else y for x,y in pairs}
            # Checks on the answer key, kept wholly outside inference.
            here = name
            chain = [here]
            while here in targets:
                here = targets[here]
                assert here not in chain
                chain.append(here)
            expected = (a,b)[side]
            if panel=="U":
                assert len(chain)==1
            else:
                assert len(chain)==h+1 and here==COLOURS[expected]
            lines = [form.format(x=x,y=targets[x]) for form,(x,_) in zip(templates,pairs)]
            rows[side*N+i] = lines+queries
            answer[side*N+i] = expected
            if i==0:
                proof.append(chain)
        u,v = rows[i],rows[i+N]
        assert u[-2:]==v[-2:]
        assert Counter(words(" ".join(u)))==Counter(words(" ".join(v)))
        assert sum(x!=y for x,y in zip(u,v))==2
        assert all(name not in x and all(t not in words(x) for t in COLOURS)
                   for x,y in zip(u,v) if x!=y)
    sc = scene(rng,N,True)
    doubled = type(sc)(*[np.concatenate((z,z)) for z in sc])
    assert all(len(words(s))<=Q for row in rows for s in row)
    assert np.all(answer[:N]!=answer[N:]) and np.bincount(answer).tolist()==[2*N//3]*3
    assert not (doubled.xy%2).any()
    return rows,answer,doubled,proof


def validation(d,c):
    key = lambda s:tuple(w.lower() for w in words(s.format(x="XXXWORD",y="YYYWORD")))
    old = {key(s) for family in (LINK,QUERY,ACTION) for s in family}
    new = {key(s) for family in TEST for s in family}
    assert not old&new and len(new)==sum(len(t) for t in TEST)
    for seed in (1,2,3):
        for k,t in DEPTH.items():
            rows,answer,view,_ = stories(k,seed,d,c)
            assert len(rows)==2*N and len(rows[0])==3*t+2
            assert all(np.array_equal(v[:N],v[N:]) for v in view)
    print("H1 template, inventory, endpoints, pairs, centres and length checked.")
