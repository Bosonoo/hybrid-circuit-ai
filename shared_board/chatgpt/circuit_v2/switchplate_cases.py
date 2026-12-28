"""SWITCHPLATE. Offline-only practice supervision anchored to the FOUNDRY generator."""
from pathlib import Path
import sys,hashlib,re
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foundry_cases as world
from foundry_cases import OBJECTS,EVENTS,TRIALS,STEPS,deck,pin,validate
from foundry_audit import DECK

ANCHORS=tuple(t.result.split()[1]for t in EVENTS)


def labels(turn):
    """Practice labels only. Supervise both demonstrations and their currently wanted effect."""
    req,_,kind,who,_=turn
    words=re.findall(r"[A-Za-z]+",req.lower())
    noun=[(n,w)for n,w in enumerate(words)if w in OBJECTS][:2]
    assert len(noun)==2 and noun[0][1]!=noun[1][1]
    points=[(n,w)for n,w in enumerate(words)if w in ANCHORS][:2]
    assert len(points)==2 and points[0][1]!=points[1][1]
    assert all(1<=b-a<=6 for (a,_),(b,_)in zip(noun,points,strict=True))
    edges=[(b,a)for (a,_),(b,_)in zip(noun,points,strict=True)]
    if kind==world.c.CANCEL:
        assert not who
        return (req,2,-1,-1,edges)
    j,=[r for r in range(2)if noun[r][1]==who[0]]
    focus,=[n for n,w in enumerate(words)if n>points[1][0]and w==points[j][1]]
    return (req,1,noun[j][0],focus,edges)


def sample(i,j,arm):
    original=world.batch(i,j,"vary"if arm=="guide"else arm)
    primary=[labels(z[1])for z in original[:4]]
    other=[original[k][0][0]for k in (0,2)]
    other.extend(v[-1][0]for v in original[:4])
    other.extend(v[(j//8+n)%len(v)][0]for n,v in enumerate(original[4:]))
    return primary+[(q,0,-1,-1,[])for q in other]


def course(i):
    assert validate()==DECK
    assert len(set(ANCHORS))==8 and not set(ANCHORS)&set(OBJECTS)
    a,b=hashlib.sha256(),hashlib.sha256()
    held={t for z in deck()for r in z[-1].values()for t in r}
    stat=Counter()
    for j in range(1,STEPS+1):
        left,right=[sample(i,j,v)for v in ("steady","vary")]
        assert len(left)==len(right)==14
        for group,h in ((left,a),(right,b)):
            assert not any(rec[0]in held for rec in group[:4])
            h.update(pin(group).encode("ascii"))
        def counts(rows):
            return tuple(Counter(re.findall("[a-z]+"," ".join(r[0]for r in lines).lower()))
                     for lines in (rows[:4],rows[4:])),Counter(r[1]for r in rows)
        assert counts(left)==counts(right)
        stat.update(r[1]for r in left)
    assert stat=={0:6400,1:2240,2:320}
    return (a.hexdigest(),b.hexdigest())


if __name__=="__main__":
    for i in (1,2,3):print(i,course(i))
