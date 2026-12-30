"""ALLRIVAL. Exact scores and explicit old banks for all-change dictionaries.

Rival indices start at one. Zero denotes the target. All word coordinates
are local to their position. No fitted readers or neural libraries required.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gapcurve_exact import score,measured


def high(s,mu):
    """Candidate for t>=1/2 when S marked comparisons have disjoint hits."""
    assert s>=1 and 0<mu<=1
    t = max(F(1,2),(s*F(mu)+s-1)/(2*s-1))
    return t,t-(1-t)*F(s-1,s)


def check_words(words):
    assert words and len(words)==len(set(words))
    length = len(words[0])
    assert length>=2 and all(len(w)==length and all(isinstance(i,int) and i>=1 for i in w)
                             for w in words)
    return length


def subsets(words):
    """Each 1 bit in the mask corresponds to a word hitting this rival."""
    L = check_words(words)
    return tuple(tuple((i,sum(1<<j for j,w in enumerate(words) if w[k]==i))
                       for i in sorted({w[k] for w in words})) for k in range(L))


def pack(words):
    """Exact maximum, breaking ties by position then rival."""
    arms = subsets(words)

    @lru_cache(None)
    def best(j,used):
        if j==len(arms):
            return ()
        total = [best(j+1,used)]
        for i,mask in arms[j]:
            if not used&mask:
                total.append(((j,i),)+best(j+1,used|mask))
        return min(total,key=lambda v:(-len(v),v))
    return best(0,0)


def slower(words):
    """Independent check by subsets of word indices at each chosen position."""
    L = check_words(words)
    options = [{v:frozenset(j for j,w in enumerate(words) if w[i]==v)
                for v in {w[i] for w in words}} for i in range(L)]

    def attempt(slots,used,marked):
        if not slots:
            yield marked
            return
        i = slots[0]
        for c,hit in options[i].items():
            if not hit & used:
                yield from attempt(slots[1:],used|hit,marked+((i,c),))

    for k in range(min(L,len(words)),0,-1):
        opts = [x for positions in combinations(range(L),k)
                for x in attempt(positions,frozenset(),())]
        if opts:
            return min(opts)
    raise AssertionError("empty dictionary")


def harms(words,R):
    check_words(words)
    assert all(max(w)<=R for w in words)
    return tuple(tuple(int(v==r) for v in w for r in range(1,R+1)) for w in words)


def column(t,charges,R):
    """Specify rival masses. Share any spare mass with all R+1 letters."""
    t = F(t)
    out = []
    for z in charges:
        assert all(1<=r<=R and 0<=m<=t for r,m in z.items())
        zero = (1-t-sum(z.values()))/(R+1)
        assert zero>=0
        probabilities = [t+zero]+[z.get(i,0)+zero for i in range(1,R+1)]
        assert sum(probabilities)==1 and min(probabilities)>=0
        out.extend(probabilities[0]-x for x in probabilities[1:])
    return tuple(out)


def lift(cols,t,u,mu,n):
    """Raise the margin to mu by a convex interpolation, then duplicate."""
    assert 0<mu<=t and u<=t and 0<len(cols)<=n
    if u<mu:
        rho = (F(mu)-u)/(t-u)
        cols = [tuple(v+(t-v)*rho for v in c) for c in cols]
    return tuple(cols)+(cols[0],)*(n-len(cols))

def disjoint(words,R,marks,t,n):
    """Reach the high-level upper bound if the packing is large enough."""
    check_words(words)
    t = F(t)
    s = len(marks)
    assert 1<=s<=min(len(words),len(words[0])) and len(dict(marks))==s
    assert F(1,2)<=t<=1 and R>=2
    assert all(any(w[j]==r for w in words) for j,r in marks)
    columns = []
    for w in words:
        assert sum(w[j]==r for j,r in marks)<=1
        masses = []
        for j,a in enumerate(w):
            r = dict(marks).get(j)
            if r is None or s==1:
                # Keep all unmarked positions safe, even on a singleton.
                masses.append({})
            else:
                other = 1 if a!=1 else 2
                masses.append({other if r==a else r:1-t})
        columns.append(column(t,masses,R))
    return lift(columns,t,t,t,n)


def special(profile,t,mu,n):
    """One or two marks per position. The third rival is auxiliary."""
    t,mu = F(t),F(mu)
    L = len(profile)
    assert L>=2 and set(profile)<={1,2} and F(1,3)<=t<=F(1,2)
    marks = [(i,c) for i,r in enumerate(profile) for c in range(1,r+1)]
    if t==F(1,3):
        u = t/len(marks)
    elif set(profile)=={2}:
        u = ((3*L-2)*t-(L-1))/(2*L)
    else:
        assert profile==(2,1)
        u = t*t
    words = tuple(tuple(c if i==j else 3 for j in range(L)) for i,c in marks)
    columns = []
    for w in words:
        masses = []
        for r,k in zip(profile,w):
            cap = t if k!=3 or r==1 else (1-t)/2
            masses.append({i:cap for i in range(1,r+1) if i!=k})
        columns.append(column(t,masses,3))
    return words,lift(columns,t,u,mu,n),max(u,mu)


def certify(words,R,cols,t,u):
    """Exact LP prices on every coordinate, including unused rivals."""
    t,u = F(t),F(u)
    H = harms(words,R)
    assert all(max(c)<=t for c in cols)
    assert all(any(all(v>=t*f for v,f in zip(c,h)) for c in cols) for h in H)
    result = measured(cols,H)
    assert result==(u,u,t), (result,u,t)
    return score(t,u)
