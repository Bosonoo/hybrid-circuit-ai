"""WAKEWIRE. Sparse incidence types at the third order in a random exchange.

All integer scores depend only on private columns and public flags.
An opening and a mark refer to sites. Date labels begin at one.
"""
from itertools import combinations
from collections import Counter
from math import comb
from fractions import Fraction as F


def shapes(k):
    """Nonempty final records. Second item gives leading multiplicity."""
    dates=list(range(1,k+1))
    def pack(*sets):
        mult=Counter(i for row in sets for i in row)
        rows=[(i,) for i in dates for j in range(2-mult[i])]
        return tuple(sorted([*sets,*rows]))
    yield 0,1,"plain",(),pack()
    for i,j in combinations(dates,2):
        yield 1,4,"join",(i,j),pack((i,j))
        yield 2,2,"repeat",(i,j),pack((i,j),(i,j))
    for x in combinations(dates,3):
        yield 2,8,"hub",x,pack(x)
        for c in x:
            a,b=([i for i in x if i!=c])
            yield 2,8,"chain",(a,c,b),pack(tuple(sorted((c,a))),tuple(sorted((c,b))))
    for i,j,h,l in combinations(dates,4):
        for x,y in (((i,j),(h,l)),((i,h),(j,l)),((i,l),(j,h))):
            yield 2,16,"split",x+y,pack(x,y)


def rank(col,origin,when,terminal=False):
    """Higher scores win. when = 0 means no commitment yet."""
    b=when
    if origin:
        if not col:return (100,)
        if len(col)==2:
            if b and col==(1,b):return (45,)
            if terminal and 1 not in col:return (55,)
        return (-1,)
    if not col:return (0,)
    if 1 in col:
        if len(col)>=3:return (70,col)
        if len(col)==2 and col[1]!=b:return (60,col)
        if len(col)==1:return (50,)
    if b:
        if col==(b,):return (40,)
        if len(col)==2 and col[-1]==b and 1 not in col:return (35,col)
    if len(col)==1:return (30,int(bool(b) and col[0]==b+1),col)
    return (10,col)


def play(k,columns,when,terminal):
    # Keep the inverse permutation at every observed date.
    live=list(range(len(columns)))
    touched=set()
    success=set(live)
    for t in range(1,k+1):
        x,y=[i for i,c in enumerate(columns)if t in c]
        live[x],live[y]=live[y],live[x]
        touched.update((x,y))
        if terminal and t<k:continue
        partial=[tuple(j for j in c if j<=t) for c in columns]
        b=when if when<=t else 0
        other=[rank(c,False,b,terminal)for c in partial]
        for origin in success.copy():
            if origin not in touched:continue
            goal=live.index(origin)
            score=other.copy()
            score[origin]=rank(partial[origin],True,b,terminal)
            if max(score)!=score[goal] or score.count(score[goal])!=1:
                success.remove(origin)
    assert len(touched)==len(columns)
    fixed=sum(x==i for i,x in enumerate(live))
    return len(success),fixed


def regret(k,when):
    if k<2:return 0
    assert when==0 or 2<=when<=k
    if when==k:return 0
    return (16*(k-when)-12) if when else 4+16*(k-2)


def third(k,when,terminal=False):
    if k<2:return 0
    if terminal:return 2*(k-1)*(4-k) if k>=3 else 0
    return -4*(k-2)*(2*k-5)-regret(k,when)


def expected(k,d,shape,order,when,terminal):
    """Deficits from two plus the number of returns on that calendar."""
    if d<2:return 0
    b=when
    if shape=="repeat":
        i,j=order
        if i!=1:return 0 if terminal else 2
        if j==b:return 2 if j==k and (not terminal or k==2) else 0
        return 4
    if shape!="chain" or 1 not in order:return 0
    _,j,l=sorted(order)
    c=order[1]
    if l==b:return 0
    if c==1:return int(j!=b)
    if c==l:return int(not terminal)
    assert c==j
    return int(b==j and l!=b+1)
