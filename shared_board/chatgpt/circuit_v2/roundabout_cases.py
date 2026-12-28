"""ROUNDABOUT. Which of two offered parcels would arrive in the requested container?"""
from pathlib import Path
from functools import lru_cache
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import viaductr_cases as source
from viaductr_cases import pin

LAYOUTS=("plain","renamed","sits","detour","shift")
DEPTHS=(1,2,4,6)
BUDGETS=(1,2,4,6)
ARMS=("hold","linear","advance","mixup","borrow")
N=16
SEED=2840643


def tests():
    return [(s,d)for s in LAYOUTS for d in DEPTHS if d>1 or s not in ("detour","shift")]


def routes(layout,depth,j):
    assert (layout,depth)in tests()and j in range(N)
    extra=layout in ("detour","shift")
    shuffled=layout in ("renamed","sits","shift")
    r=random.Random(SEED+3253*j+7919*depth+811*int(extra))
    old=source.old
    begin=r.sample(source.FRESH if shuffled else old.STAGES[0],4)
    end=r.sample(source.PLACES if shuffled else old.ENDS,4)
    if shuffled:
        name=r.sample(old.ALIAS if depth==6 else source.INTER,4*(depth-1))
        middle=[name[i:i+4]for i in range(0,len(name),4)]
    else:middle=[r.sample(old.STAGES[i],4)for i in range(1,depth)]
    paths=[list(x)for x in zip(begin,*middle,end,strict=True)]
    if extra:
        # One offered route is a step shorter. Equalise word and link counts
        # by diverting an unoffered path through the leftover stop.
        paths[3].insert(-1,paths[1].pop(-2))
    words=sum(paths,[])
    assert len(set(words))==len(words)==4*(depth+1)and set(words)<=source.holdout()
    turn=(depth-1)//2 if depth>1 else 0
    order=list(range(4*depth))
    r.shuffle(order)
    out=[]
    for swapped in (False,True):
        follow=[w[:]for w in paths]
        if swapped:
            a,b=follow[:2]
            a[turn+1:],b[turn+1:]=b[turn+1:],a[turn+1:]
        pairs=[(a,b)for route in follow for a,b in zip(route,route[1:])]
        edges=[pairs[k]for k in order]
        # At unequal lengths swapping prefixes changes the number of rows in
        # each path. Use one common shuffled source order in both worlds.
        if swapped:edges=[(a,dict(edges)[a])for a,_ in out[0][0]]
        out.append((edges,tuple(begin[:2]),tuple(end[:3])))
    return tuple(out)


@lru_cache(None)
def block(s,d):
    return tuple(v for j in range(N)for v in routes(s,d,j))


def describe(layout,facts):
    return source.text(facts,"sits"if layout=="sits"else"in")


def oracle(facts,menu,goal):
    table=dict(facts)
    outcomes=[]
    for entry in menu:
        a=entry
        seen=set()
        while a in table:
            assert a not in seen
            seen.add(a)
            a=table[a]
        outcomes.append(len(seen)if a==goal else 0)
    assert sum(x>0 for x in outcomes)<=1
    return (0 if max(outcomes)==0 else 1+outcomes.index(max(outcomes))),max(outcomes)


def seal():
    deck=[]
    unique=set()
    for s,d in tests():
        group=block(s,d)
        assert len(group)==2*N
        for n,(facts,menu,goals)in enumerate(group):
            twin=group[n^1]
            assert (menu,goals)==twin[1:]and sorted(sum(facts,()))==sorted(sum(twin[0],()))
            assert [a for a,b in facts]==[a for a,b in twin[0]]
            assert sum(x!=y for x,y in zip(facts,twin[0],strict=True))==2
            lines=describe(s,facts)
            assert len(lines)==d and max(len(t.split())for t in lines)<=24
            stamp=pin(lines)
            assert stamp not in unique
            unique.add(stamp)
            for r in (0,1):
                offers=menu[::-1]if r else menu
                for k,g in enumerate(goals):
                    gold,hops=oracle(facts,offers,g)
                    expected=d-int(k==1 and s in ("detour","shift"))if k<2 else 0
                    assert gold==(1+(k^r^(n%2))if k<2 else 0)and hops==expected
            deck.append((s,d,n,facts,menu,goals,lines))
    assert len(deck)==576
    return pin(deck)


if __name__=="__main__":print(seal())
