"""SECONDWIRE. Complete priorities with the second distinguished exchange."""
from pathlib import Path
from collections import Counter
from itertools import combinations
from math import comb
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wakewire as w


def rank(c,origin,b,t):
    if t==1:return w.rank(c,origin,0)
    if origin:
        if not c:return (100,)
        if c==(1,2):return (49,)
        if b and c==(2,b):return (45,)
        return (-1,)
    if not c:return (0,)
    if 2 in c:
        if len(c)>=3 and 1 not in c:return (70,c)
        if len(c)==2 and 1 not in c and b!=c[1]:return (60,c)
        if len(c)==1:return (50,)
    if c==(1,2):return (47,)
    e=b if b else 3
    if c==(e,):return (40,)
    if b and len(c)==2 and c[1]==b and c[0]!=2:return (35,c)
    if len(c)==1:return (30,int(bool(b) and c[0]==b+1),c)
    return (10,c)


def survive(k,cols,low):
    voters=set(range(len(cols)))
    current=list(range(len(cols)))
    for t in range(1,k+1):
        a,z=(j for j,col in enumerate(cols)if t in col)
        current[a],current[z]=current[z],current[a]
        x=[tuple(i for i in col if i<=t)for col in cols]
        b=low if low<=t else 0
        plain=[rank(c,False,b,t)for c in x]
        for h in list(voters):
            s=plain.copy()
            s[h]=rank(x[h],True,b,t)
            who=current.index(h)
            if s[who]<=max(v for i,v in enumerate(s) if i!=who):
                voters.discard(h)
    return voters


def candidate(k,b):
    if k<=2:return 0
    if not b:return 16*(k-2)-8
    return 4 if b==k else 16*(k-b)-8


def cost(k,b,shapes=w.shapes):
    sizes=Counter()
    for d,m,kind,o,cols in shapes(k):
        losses=2+2*(kind=="repeat")-len(survive(k,cols,b))
        if d<2:assert not losses,(k,b,d,kind,o,cols,losses)
        if losses:sizes[kind,o]=m*losses
    return sizes
