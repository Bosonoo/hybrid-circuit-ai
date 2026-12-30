"""TILTSUM. Verify the comparisons of TILTSUM.md.

Local standard library only. W is an unnormalized passing sum, never a
probability. For direct deletion checks the unit is the mass of the cut
level. Every logarithm and exponential used in a comparison is enclosed.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from math import comb, gcd, lcm
from pathlib import Path
import argparse
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tiltcut import interval, shell
from tiltcut_check import report
from tiltedge import order, band, analytic

SCALE = 10**20


def floor(x):
    return x.numerator//x.denominator


def ceil(x):
    return -floor(-x)


@lru_cache(maxsize=128)
def exponential(j):
    """Exp(1/j) with a geometric bound on the Taylor remainder."""
    assert j >= 1
    last = value = F(1)
    for i in range(1, 35):
        last /= i*j
        value += last
    return value, value + 2*last/(35*j)


@lru_cache(maxsize=200000)
def log_part(a, b):
    """Floor/ceiling enclosures of SCALE log(a/b), 1 <= a/b <= 2."""
    assert b <= a <= 2*b
    if a == b:
        return 0, 0
    # log(y) = 2 sum u^(2i+1)/(2i+1) where u=(y-1)/(y+1).
    # The remainder after 24 terms on [1,2] is at most
    # 2 * (1/3)^49 * 9 / (8 * 49) < 1/SCALE.
    assert 18*SCALE < 8*49*3**49
    u, v = a-b, a+b
    x, y = 2*SCALE*1000*u, v
    square, den = u*u, v*v
    lo = 0
    for i in range(24):
        lo += x//((2*i+1)*y)
        x *= square
        y *= den
    return lo//1000, (lo+24+1000+999)//1000


@lru_cache(maxsize=300000)
def log_bounds(a, b):
    assert 0 < b <= a
    r = max(0, a.bit_length()-b.bit_length()-1)
    if a >= b << (r+1):
        r += 1
    return tuple(m+r*o for m, o in zip(log_part(a, b << r),
                                      log_part(2, 1), strict=True))


@lru_cache(maxsize=1000)
def proposed(k, l):
    assert 3 <= k <= l
    D = k*l
    L, U = interval(shell("slice", k+l, k), -1, 72)
    e, f = exponential(1)
    r, s = ((u-1)*k for u in exponential(k))
    t, v = ((u-1)*l for u in exponential(l))
    if k == 3:
        other = (F(18, 25)*D*e/s, F(18, 25)*D*f/r)
    else:
        other = (F(3, 2)*(D-1)*e/(s+v), F(3, 2)*(D-1)*f/(r+t))
    assert other[1] < L <= U
    return (L, U), other


def spectrum(scores, k, rev):
    """Coefficient of x^k in the product of 1+x*y^s over vertices."""
    poly = [Counter() for _ in range(k+1)]
    poly[0][0] = 1
    for j, s in enumerate(order(scores, rev)):
        for t in range(min(k, j+1), 0, -1):
            for u, mass in poly[t-1].items():
                poly[t][u+s] += mass
    spec = tuple(sorted(poly[-1].items()))
    assert sum(n for _, n in spec) == comb(len(scores), k)
    assert spec[0][0] == sum(scores[:k]) and spec[-1][0] == sum(scores[-k:])
    return spec


@lru_cache(maxsize=30000)
def single(spec, cut):
    return interval(spec, cut, 48)


def extrema(n, k, rev):
    l = n-k
    (K, K1), (B, B1) = proposed(k, l)
    results = []
    sets = list(combinations_with_replacement(range(5), n-1))[1:]
    assert len(sets) == comb(n+3, 4)-1
    bound = [(F(0), F(0)), (F(0), F(0))]
    chosen = [None, None]
    counts = [0, 0]
    ties = unresolved = 0
    for a in order(sets, rev):
        scores = (0,)+a
        spec = spectrum(scores, k, rev)
        common = gcd(*(x for x in scores))
        low = spec[0][0]
        reduced = tuple(((s-low)//common, w) for s,w in spec)
        for cut,_ in order(spec[:-1], rev):
            m = sum(w for v,w in spec if v>cut)
            idx = int(m>1)
            counts[idx] += 1
            L,U = single(reduced, (cut-low)//common)
            u,v = (B,B1) if idx else (K,K1)
            if L > v:
                raise AssertionError((n, k, scores, cut, L, v))
            if U >= u:
                if m==1 and scores[:l]==(0,)*l and scores[l:]==(a[-1],)*k and cut==(k-1)*a[-1]:
                    ties += 1
                else:
                    unresolved += 1
            # Maximal lower endpoint, then deterministic lexicographic tie rule.
            old = bound[idx]
            token = (scores, cut, m)
            if old[0]<L or (old[0]==L and token<chosen[idx]):
                chosen[idx] = token
            bound[idx] = (max(old[0], L), max(old[1], U))
    assert ties==4 and bound[0][0]<=K1 and bound[0][1]>=K
    row = dict(rank=k, other=l, trials=len(sets), first=counts[0], multiple=counts[1],
               ties=ties, unresolved=unresolved)
    for name, val in (("sharp",(K,K1)), ("cap",(B,B1)),
                      ("first_max",bound[0]), ("multi_max",bound[1])):
        band(row,name,*val)
    for i,name in enumerate(("one","other")):
        scores,t,m = chosen[i]
        row[name+"_list"] = "s"+"".join(map(str,scores))
        row[name+"_cut"] = t
        row[name+"_size"] = m
        assert scores == tuple(sorted(scores))
        # Check the reported point via the actual combinations with no rescaling.
        verify = Counter(sum(x) for x in combinations(scores,k))
        L,U = interval(tuple(sorted(verify.items())),t,62)
        assert L<=bound[i][1] and U>=bound[i][0]
    return row


@lru_cache(maxsize=72)
def fibers(n,k):
    """Every row or column is a deletion fiber in one orientation."""
    words = tuple(sum(1<<i for i in w) for w in combinations(range(n), k))
    full = (1<<n)-1
    def build(mask,r):
        used = {}
        for i,w in enumerate(words):
            for j in range(n):
                if (w^mask)>>j&1:
                    used.setdefault((w^mask)^(1<<j), []).append(i)
        assert len(used)==comb(n,r-1) and all(len(y)==n-r+1 for y in used.values())
        return tuple(tuple(t) for t in used.values())
    return words, build(0,k), build(full,n-k)


def one_side(k, l, cells, w, unit, F_sum, active, all_hits, rev):
    """Charge upper bounds, scaled by Q*SCALE^2.

    The sum within the logarithm is separate from neighbor counting.
    Every charge is at most the assigned outside mass by concavity.
    """
    Q = lcm(*range(1,l+2),k)
    size = Q*SCALE*SCALE
    exp_hi = ceil(exponential(k)[1]*SCALE)
    contributions = [0]*len(w)
    prices = [0]*len(w)
    total = ent = 0
    for members in order(cells,rev):
        here = [i for i in members if active[i]]
        q = len(here)
        if not q:
            continue
        inside = sum(w[i] for i in here)
        mass = sum(w[i] for i in members)
        outside = mass-inside
        assert 0<=outside<=(l+1-q)*unit
        down, up = log_bounds(mass, inside)
        ent += inside*down
        # exp(1/k) * (k*log + k-1) - k, divided by k.
        estimate = inside*(exp_hi*(k*up+(k-1)*SCALE)-k*SCALE*SCALE)
        # Pick a common multiple for the k and q denominators.
        estimate = min(estimate*(Q//k),outside*size)
        # Use a ceiling after the split. For the elementary price the
        # division is exact. The upper bound remains conservative.
        price = outside*size//q
        charge = -((-estimate)//q)
        assert charge<=price
        for i in here:
            contributions[i] += charge
            prices[i] += price
        total += q*charge
    assert total==sum(contributions) and sum(prices)<=k*l*unit*size*sum(active)
    lhs = F_sum*log_bounds(all_hits, F_sum)[1]
    assert ent>=lhs, (k,l,ent,lhs)
    norm = unit*k*l*size
    return contributions,prices,norm


def audit(n,k,scores,cut,closed,a,b,rev,counts):
    l = n-k
    S,R,C = fibers(n,k)
    val = tuple(sum(g for j,g in enumerate(scores) if mask>>j&1) for mask in S)
    active = tuple(x>=cut if closed else x>cut for x in val)
    m = sum(active)
    if m<2:
        return
    counts["panels"] += 1
    if closed:
        counts["closed"] += 1
    upper = max(val)
    w = [a**x*b**(upper-x) for x in val]
    unit = a**cut*b**(upper-cut)
    assert all((x>=unit if y else x<=unit) for x,y in zip(w,active))
    inside = [i for i,y in enumerate(active) if y]
    weights = sum(w[i] for i in inside)
    total = sum(w)
    down,draw,d = one_side(k,l,R,w,unit,weights,active,total,rev)
    up,uraw,u = one_side(l,k,C,w,unit,weights,active,total,rev)
    D = k*l
    large = {i for i in inside if 3*w[i]>=4*unit}
    exceptional = None
    for i in order(inside,rev):
        j = next((j for j in large if (S[i]^S[j]).bit_count()==2),None)
        both = down[i]*u+up[i]*d
        if j is not None:
            counts["neighbor"] += 1
            # For a given heavy neighbor, verify the two cross-products
            # on all replacements in a row and column without a hit.
            cross(S,i,j,n,active,w,unit,counts)
            assert 2*D*(draw[i]*u+uraw[i]*d)<=3*(D-1)*u*d
            if k==3:
                assert 3*draw[i]<=2*d
        elif i not in large:
            counts["light"] += 1
            if k==3:
                assert (100*down[i]<=71*d if l==3 else 20*down[i]<=13*d)
            else:
                assert 5*down[i]<3*d and 5*up[i]<3*u
        else:
            counts["special"] += 1
            assert exceptional is None and large=={i} and w[i]==max(w)
            exceptional = i
        if i!=exceptional:
            assert (25*down[i]<18*d if k==3 else 2*D*both<=3*(D-1)*u*d)
    if exceptional is not None:
        i = exceptional
        j = next(j for j in inside if (S[i]^S[j]).bit_count()==2)
        pair = (down[i]+down[j])*u+(up[i]+up[j])*d
        assert (25*(down[i]+down[j])<36*d if k==3 else D*pair<3*(D-1)*u*d)
    combi = sum(down)*u+sum(up)*d
    if k==3:
        assert 25*sum(down)<18*m*d
    else:
        assert 2*D*combi<=3*(D-1)*u*d*m
    counts["members"] += m
    counts["full"] += int(m==len(S))


@lru_cache(maxsize=8)
def indexed(S):
    return {x:i for i,x in enumerate(S)}


def cross(S,i,j,n,active,w,unit,counts):
    lookup = indexed(S)
    A = S[i]
    B = S[j]
    r0,c0 = A&~B,B&~A
    rows = [1<<s for s in range(n) if A>>s&1]
    cols = [1<<s for s in range(n) if not (A>>s&1)]
    lone_r = [r for r in rows if not any(active[lookup[A^r^c]] for c in cols)]
    lone_c = [c for c in cols if not any(active[lookup[A^r^c]] for r in rows)]
    for r in lone_r:
        for c in lone_c:
            t,p,q = (lookup[x] for x in (A^r^c,A^r0^c,A^r^c0))
            assert not (active[t] or active[p] or active[q])
            assert w[t]*w[j]==w[p]*w[q] and 4*w[t]<=3*unit
            counts["crosses"] += 1


def direct(n,k,a,b,rev):
    cnt = Counter()
    cases = list(combinations_with_replacement(range(4),n-1))[1:]
    for arr in order(cases,rev):
        x = (0,)+arr
        levels = sorted(set(sum(t) for t in combinations(x,k)))
        for t in order(levels,rev):
            for closed in order([True,False],rev):
                audit(n,k,x,t,closed,a,b,rev,cnt)
    assert cnt["members"]==cnt["light"]+cnt["neighbor"]+cnt["special"]
    assert cnt["full"]==len(cases)
    return dict(rank=k,other=n-k,base=a,divisor=b,lists=len(cases),
                **{i:cnt[i] for i in ("panels","closed","full","members","light",
                                       "neighbor","special","crosses")})


def add(p,q):
    t=Counter(p)
    t.update(q)
    return dict(t)


def scale(p,s):
    return {ij:v*s for ij,v in p.items()}


def times(p,q):
    t=Counter()
    for (i,j),a in p.items():
        for (m,n),b in q.items():
            t[i+m,j+n] += a*b
    return dict(t)


def square(p):
    return times(p,p)


def scalar(rev):
    """Independent proof of positivity in a tensor Bernstein basis.

    Variables in X,Y are rescaled from the unit square to [0,1/4]^2.
    The polynomials below are in the unit square coordinates.
    """
    X, Y, one = {(1,0):F(1,4)}, {(0,1):F(1,4)}, {(0,0):F(1)}
    A = add(scale(one,2),add(scale(add(X,Y),F(1,2)),scale(add(square(X),square(Y)),F(1,6))))
    def box(c):
        return times(add(one,scale(X,-c)),add(one,scale(Y,-c)))
    P,Q = box(1),times(box(1),box(2))
    rhs = scale(add(one,scale(times(X,Y),-1)),F(8157,2000))
    sub = add(rhs,scale(times(add(one,scale(Q,F(-1,16))),A),-1))
    polynomial = add(times(add(P,scale(Q,F(1,3))),square(A)),scale(square(sub),-1))
    assert all(0<=i<=8 and 0<=j<=8 for i,j in polynomial)
    values = []
    for i in order(range(9),rev):
        for j in order(range(9),rev):
            b=sum(v*F(comb(i,s)*comb(j,t),comb(8,s)*comb(8,t))
                  for (s,t),v in polynomial.items())
            assert b>0
            values.append(dict(i=i,j=j,numerator=b.numerator,denominator=b.denominator))
    assert min(F(w["numerator"],w["denominator"]) for w in values) == F(41117774599,2359296000000)
    return values


def bounds(k,l):
    (lo,hi),(a,b) = proposed(k,l)
    assert b<lo
    c,d=analytic(k,l)
    f,g=analytic(l,k)
    assert hi<min(c,f)
    r = dict(rank=k,other=l)
    for name,L,U in (("sharp",lo,hi),("cap",a,b),("prev",min(c,f),min(d,g)),
                     ("share",a/hi,b/lo)):
        band(r,name,L,U)
    return r


def run(rev,write,elapsed):
    assert elapsed>=0
    clock = time.monotonic()
    def stamp():
        t=time.monotonic()-clock
        assert elapsed+t<14400
        return round(t,3)
    def cases():
        rows=[]
        for n in order(range(6,14),rev):
            for k in order(range(3,n//2+1),rev):
                rows.append(extrema(n,k,rev))
                print("scores",k,n-k,rows[-1]["multiple"],rows[-1]["unresolved"],stamp(),flush=True)
        report("uniform",rows,("rank","other"),write)
        print("score count",{j:sum(v[j] for v in rows) for j in
                            ("trials","first","multiple","ties","unresolved")},flush=True)
    def charges():
        rows=[]
        for n in order(range(6,10),rev):
            for k in order(range(3,n//2+1),rev):
                for a,b in order(((5,4),(2,1)),rev):
                    rows.append(direct(n,k,a,b,rev))
                    print("fibers",k,n-k,a,rows[-1]["panels"],stamp(),flush=True)
        report("charges",rows,("rank","other","base"),write)
        print("charges",{j:sum(v[j] for v in rows)
                         for j in ("panels","closed","full","members","light",
                                   "neighbor","special","crosses")},flush=True)
    def macros():
        report("scalar",scalar(rev),("i","j"),write)
        check=[bounds(k,k*j) for k in order((3,4,5,6,8,16,32,64),rev)
               for j in order((1,2),rev)]
        report("uniform_bounds",check,("rank","other"),write)
    for fn in order((macros,charges,cases),rev):
        fn()
    print("seconds",stamp())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    p.add_argument("--elapsed",type=float,default=0)
    arg=p.parse_args()
    run(arg.reverse,arg.write,arg.elapsed)
