"""Frozen preceding operations. No answer table is part of a message."""
from pathlib import Path
from functools import lru_cache
import sys,random,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_cases as c
from worksheet_exam import problem,LEVELS,pin


@lru_cache(None)
def deck(i):
    assert i in (1,2,3)
    source=set()
    for j in range(1,641):
        for batch in c.contacts(i,j)[:2]:
            source.add(tuple(t[0]for t in batch[:4]))
    choices=[]
    for use,pair in enumerate((c.SEEN,c.HOLD)):
        for j,(n,k)in enumerate(pair):
            rng=random.Random(187223+i*431+use*37+j)
            for _ in range(500):
                a,b=rng.sample(c.PEOPLE,2)
                plus,minus=c.sums(rng,n,k,a,b,rng.choice(c.THINGS))
                u,v=map(int,re.findall("[0-9]+",plus[0][0]))
                if {n+k,n-k}&{u+v,u-v}:continue
                assert not(u==n or v==k)
                if any(tuple(t[0]for t in x[:4]) in source for x in (plus,minus)):continue
                assert plus[1:4]==minus[1:4] and plus[0][0]!=minus[0][0]
                assert [int(t[0][1])for t in (plus,minus)]==[u+v,u-v]
                # The fourth contact is common to both and asks for no response.
                for direction,history in enumerate((minus,plus)):
                    lines=tuple(t[0]for t in history[:4])
                    assert history[3][1]=="" and len(lines)==4
                    choices.append((use,j,direction,lines,u,v))
                break
            else:raise AssertionError("no independent practice-shaped prefix")
    assert len(set(t[3]for t in choices))==len(choices)==48
    return tuple(choices)


def probes(use,j):
    return tuple((p,r,problem(p,j,r)["math"])for p in (LEVELS[use],LEVELS[use+2])for r in (0,1))


def audit(i):
    rows=deck(i)
    contrasts=set()
    for u,j,s,lines,x,y in rows:
        assert x>y and (x,y) in c.PRACTICE
        assert all(q.isascii()and len(q)<512 for q in lines)
        for p,r,line in probes(u,j):
            assert line not in lines
            contrasts.add(line)
    assert len(contrasts)==96
    return pin((rows,[probes(u,j)for u,j,_,_,_,_ in rows]))


if __name__=="__main__":
    for i in (1,2,3):print(i,audit(i))
