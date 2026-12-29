"""GLOSSARY. Known introductions, new requests, no labels in the word sequence."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midpoint_cases as base
from midpoint_cases import FRAMES, DESIGN, VIEWS, KINDS, words, pin, inventory

PANELS=("request","lexical")
KINDS_BY_PANEL=dict(request=base.FAMILIES,lexical=("related","alternative","negative"))
ARMS=("fixed","equal","narrow","many","indirect")
KEYS=base.KEYS["request"]
OPEN=("Which puppy did the postman find in the snow?",
      "Write a story about the girl with a little drum.",
      "Where is the parcel the pianist left for me?",
      "Give me the name of the doctor in the book.")
LEX=(
    (("please share your reply","leave my request unanswered"),
     ("tell me your answer please","refrain from giving an answer")),
    (("reply now rather than wait","wait rather than reply now"),
     ("choose a reply over silence","choose silence over a reply")),
    (("do not leave this unanswered","do not reply to my request"),
     ("do not keep your reply to yourself","do not send your reply to me")),
)


@lru_cache(None)
def block(p,j):
    if p=="request":return base.block(p,j)
    assert p=="lexical"
    frame,mark,rival=KEYS[j]
    reject,active=FRAMES[frame]
    groups=[]
    for op,m,t in DESIGN:
        target,other=LEX[m][t],LEX[m][1-t]
        q=[]
        for order,y in product((0,1),repeat=2):
            clauses=[reject+' "'+other[y^int(rival=="conflict")]+'."',active+' "'+target[y]+'."']
            line=OPEN[op]+" "+" ".join(clauses[::1-2*order])
            if mark=="comma":line=line.replace('." ','," ',1)
            q.append(line)
        groups.append(q)
    return groups


def lines(panel):
    return [s for j in range(len(KEYS)) for g in block(panel,j) for s in g]


@lru_cache(None)
def audit(i):
    assert i in (1,2,3) and len(DESIGN)==len(KEYS)==24
    seen={s for group in base.teaching(i) for s,_ in group}
    revised={a:[s for k in range(128) for s,_ in base.indirect.batch(i,k,a)] for a in ARMS[2:]}
    known=seen.union(*(set(v) for v in revised.values()))
    quotes={s.rstrip(".,") for line in known for s in line.split('"')[1::2]}
    assert all(not (set(pair)&quotes) for v in LEX for pair in v)
    count=lambda x:sum("unanswered" in words(s) for s in x)
    exposure={a:count(lines_) for a,lines_ in revised.items()}
    assert count(seen)==exposure["narrow"]==0 and exposure["many"]==exposure["indirect"]>0
    assert all(Counter(words(a))==Counter(words(b)) for a,b in LEX[1])
    assert all(s.startswith("do not ") for pair in LEX[2] for s in pair)
    tests={}
    for panel in PANELS:
        entries=lines(panel)
        assert len(entries)==2304 and known.isdisjoint(entries)
        assert all(s.isascii() and len(s)<=256 and 1<=len(words(s))<=52 for s in entries)
        tests[panel]=inventory(entries)
        for j,(_,_,kind) in enumerate(KEYS):
            if kind!="conflict":continue
            g=block(panel,j)
            for k in range(0,24,2):
                for n in range(4):
                    a,b=g[k][n],g[k+1][3-n]
                    assert a!=b and Counter(words(a))==Counter(words(b))
    assert set(lines("lexical")).isdisjoint(lines("request"))
    return dict(seed=i, exposure=exposure, tests=tests, arms=list(ARMS), controls=pin(revised))


if __name__=="__main__":
    for n in (1,2,3):
        x=audit(n)
        print("GLOSSARY",n,pin(x),x["exposure"],[z["distinct"] for z in x["tests"].values()])
