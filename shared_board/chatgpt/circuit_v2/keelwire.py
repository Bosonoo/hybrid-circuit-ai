"""KEELWIRE. Prescribed pivots and lower bounds using only local components.

Calendar columns contain the sorted exchange numbers, starting at one.
Network outputs do not enter any of these synthetic mathematical tests.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import comb,perm
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import wakewire as w
import secondwire as s


def modes(k):
    assert k>=2
    yield "end",1,k
    for p in (1,2):
        for b in (0,*range(p+1,k+1)):
            yield "whole",p,b
    for p in range(3,k+1):
        yield "shift",p,0


def shifted(c,opened,t,p):
    """No low partner. The singleton that leads can change at p."""
    if t<p:return w.rank(c,opened,0)
    if opened:return (100,) if not c else (-1,)
    if not c:return (0,)
    if p in c:
        if len(c)>=3:return (70,c)
        if len(c)==2:return (47 if c[1]==p else 60,c)
        return (50,)
    return (30 if len(c)==1 else 10,c)


def prior(c,opened,t,mode):
    task,p,last=mode
    if task=="shift":return shifted(c,opened,t,p)
    b=last if last<=t else 0
    if p==2:return s.rank(c,opened,b,t)
    return w.rank(c,opened,b,task=="end")


def survive(k,cols,mode):
    # Forward token location by origin, retaining the actual winning indices.
    who=list(range(len(cols)))
    live=set(who)
    end=mode[0]=="end"
    for t in range(1,k+1):
        x,y=[j for j,z in enumerate(cols)if t in z]
        who=[y if j==x else x if j==y else j for j in who]
        if t!=k and end:continue
        if not live:break
        prefix=[tuple(h for h in c if h<=t)for c in cols]
        level=[prior(c,False,t,mode)for c in prefix]
        best=sorted(range(len(cols)),key=level.__getitem__,reverse=True)[:3]
        for o in live.copy():
            if not prefix[o]:
                assert who[o]==o
                continue
            goal=who[o]
            home=prior(prefix[o],True,t,mode)
            other=[i for i in best if i!=o]
            if goal==o:
                if home<=level[other[0]]:live.remove(o)
            elif (other[0]!=goal or level[goal]<=home or
                    (len(other)>1 and level[other[1]]==level[goal])):
                live.remove(o)
    assert len(live)<=2+sum(a==i for i,a in enumerate(who)) or not live
    return live


def component(cols,p):
    days={p}
    while True:
        out={i for i,c in enumerate(cols)if days.intersection(c)}
        more={d for i in out for d in cols[i]}
        if days==more:return out,days
        assert days<more
        days=more


def single(cols,d):
    return cols.count((d,))==2


@lru_cache(None)
def projected(k,internal,mode):
    """Which starts must still win, and which external days must be isolated?"""
    assert mode[0]!="shift"
    days={d for c in internal for d in c}
    p,b=mode[1:]
    assert p in days
    outside=set(range(1,k+1))-days
    padded=internal+tuple((d,) for d in sorted(outside)for _ in range(2))
    winners=survive(k,padded,mode)
    columns=tuple(padded[i]for i in sorted(winners))
    specific={c[0]for c in columns if c[0]in outside}
    assert len(specific)<=1
    if b in outside:specific.add(b)
    extra=min(2,len(outside))
    assert len(specific)<=extra
    specific.update(sorted(outside-specific)[:extra-len(specific)])
    # Equal columns have the same status under a relabeling of their sites.
    assert all(columns.count(c)==padded.count(c)for c in columns)
    return columns,frozenset(specific)


def inc(k,mode):
    """Oriented counts of promised wins for the component of the pivot.

    Record (reserved edges, reserved sites) -> multiplicity. For a correct
    term only this small pattern needs to be embedded without outside contact.
    """
    task,p,b=mode
    if task=="shift":
        return Counter({(1,2):2,(2,3):8*(k-1)-4*(p-2),(3,4):48*comb(k-p,2)})
    sums=Counter({(1,2):2,(2,3):8*(k-1)})
    a=Counter()
    def add(edges,cols,weight):
        winners,specific=projected(k,tuple(sorted(cols)),mode)
        a[edges]+=weight*len(winners)
        h=len(specific)
        sums[edges+h,len(cols)+2*h]+=weight*len(winners)
    for j in range(1,k+1):
        if j!=p:add(2,[tuple(sorted((p,j)))]*2,2)
    for i,j in combinations([t for t in range(1,k+1)if t!=p],2):
        dates=sorted((p,i,j))
        add(3,[tuple(dates),*((t,)for t in dates)],8)
        for c in dates:
            x,y=[t for t in dates if t!=c]
            add(3,[(x,),(y,),tuple(sorted((x,c))),tuple(sorted((y,c)))],8)
    if task=="end":sums[3,4]+=4*comb(k-1,2)
    c=w.third(k,k,True) if task=="end" else w.third(k,k)-(
        w.regret(k,b) if p==1 else s.candidate(k,b))
    assert a[2]<=8*(k-1) and a[3]<=64*comb(k-1,2)
    assert c==-4*(k-1)-32*(k-1)*(k-2)+sum(a.values())+4*comb(k-1,2)*(task=="end")
    return sums


def small(r,v,k,n):
    """One specified oriented isolated pattern. Other edges arbitrary."""
    assert 1<=r<=k and 2<=v<=2*r and n>=2
    if v>n:return F()
    return F(perm(n,v)*((n-v)*(n-v-1))**(k-r),(n*(n-1))**k)


def expected(k,n,hist):
    return sum((m*small(r,v,k,n) for (r,v),m in hist.items() if m),F())


def coefficient(k,mode):
    task,p,b=mode
    if task=="end":return w.third(k,k,True)
    assert task=="whole" and p in (1,2)
    return w.third(k,k)-(w.regret(k,b)if p==1 else s.candidate(k,b))


def warranty(k,cols,mode):
    """Check (5) and (6) on one possibly dense calendar."""
    task,p,b=mode
    sites,dates=component(cols,p)
    r,v=len(dates),len(sites)
    off=sorted(set(range(1,k+1))-dates)
    total=0
    needed=set()
    check=[]
    if r==1:
        total=2
        needed.update(sites)
        if task=="end":
            for i,j in combinations(off,2):
                if cols.count((i,j))==2:
                    total+=2
                    needed.update(h for h,c in enumerate(cols)if c==(i,j))
    elif (r,v)==(2,3):
        x=next(iter(dates-{p}))
        total=1 if task=="shift" and 1<x<p else 2
        check.append((sites,total))
    elif (r,v) in ((2,2),(3,4)):
        if task=="shift":
            if r==3 and min(dates)==p:
                central=[i for i in dates if all(len(z)>=2 for z in cols if i in z)]
                total=1 if central and central[0] in (p,max(dates)) else 2
                check.append((sites,total))
        else:
            core=tuple(cols[i]for i in sorted(sites))
            winners,extra=projected(k,core,mode)
            if all(single(cols,i)for i in extra):
                total=len(winners)
                needed.update(j for j,c in enumerate(cols)if c in winners)
                assert total==len(needed)
    if total:
        live=survive(k,cols,mode)
        assert needed<=live and len(live)>=total,(k,cols,mode,live,needed,total)
        for z,d in check:assert len(live&z)>=d
    return total


def interval(k,n,mode):
    # E S, never a probability directly.
    assert n>=512*k
    t,p,b=mode
    m=max(0,p-2)
    c=w.third(k,k) if t=="shift" else coefficient(k,mode)
    center=2-F(4*m,n)+F(c,n*n)
    return (center-1024*F(k**3,n**3)-100*F(m*k,n*n),
            center+4096*F(k**3,n**3)+1000*F(m*k,n*n))
