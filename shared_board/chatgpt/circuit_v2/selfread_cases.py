"""SELFREAD. The exact same question pixels for a matched group of writers."""
from collections import defaultdict
from relevance_cases import freeze,EXAMS,SIZE,sig
from relevance_fit import LOCK

ASK=["Please remind me of our main character's name.","Just their name, please. What was it?","What's the name of the hero we chose?"]
EXAM=63801193
BRANCHES=("own","own_twin","own_empty")


def screen(q):
    return dict(check=ASK[q],index=q*2,salt=EXAM)


def cases():
    training,tests,_,key=freeze()
    assert key==LOCK and len(set(ASK))==3
    assert not set(ASK)&{x[0] for r in training for x in r}
    assert all(max(map(len,(q,r["origin"])))<=68 and r["origin"] not in q
               for q in ASK for p in tests.values() for r in p)
    return tests,sig(dict(earlier=key,displays=[screen(j) for j in range(len(ASK))]))


def pairs(rows):
    # Before looking at any chosen routes, sort by predetermined case index.
    groups=defaultdict(lambda:([],[]))
    for r in sorted(rows,key=lambda r:r["j"]):
        if not r["eligible"]:
            continue
        got,need=groups[r["image"]]
        if r["direct"]:
            got.append(r["j"])
        elif r["offered"]:
            need.append(r["j"])
    return [(a,b) for left,right in groups.values() for a,b in zip(left,right)]
