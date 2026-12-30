"""Fixed dictionaries. Pure Python exact arithmetic, no learned inputs.

Word symbols start at 1. The target is 0. Fractions t,u are replacement
ODDS. All row vectors store target-minus-rival probabilities, position first.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from allrival import check_words, column, pack, certify
from sourcehull import price


def orbit_partition(L, R):
    """All words, exact bit-mask representatives, cardinalities, fixed-set check."""
    words = tuple(product(range(1, R+1), repeat=L))
    assert 2 <= L <= 4 and 2 <= R <= 3 and L+R <= 6 and len(words) <= 16
    ix = dict(zip(words, range(len(words))))
    maps = []
    fixed = 0
    for pos in permutations(range(L)):
        for codes in product(tuple(permutations(range(1, R+1))), repeat=L):
            # Word permutation, one independent alphabet relabeling per slot.
            sigma = tuple(ix[tuple(codes[i][w[p]-1] for i,p in enumerate(pos))]
                          for w in words)
            assert sorted(sigma) == list(range(len(words)))
            maps.append(tuple(1 << v for v in sigma))
            seen = set()
            cycles = 0
            for i in range(len(words)):
                if i not in seen:
                    cycles += 1
                    while i not in seen:
                        seen.add(i)
                        i = sigma[i]
            fixed += (1 << cycles)-1
    assert len(set(maps)) == len(maps)
    remaining = set(range(1, 1 << len(words)))
    ans = []
    for mask in range(1, 1 << len(words)):
        if mask not in remaining:
            continue
        active = tuple(j for j in range(len(words)) if (mask >> j) & 1)
        orbit = set(sum(row[j] for j in active) for row in maps)
        assert min(orbit) == mask and orbit <= remaining
        assert len(maps) % len(orbit) == 0
        remaining.difference_update(orbit)
        ans.append((mask, len(orbit), tuple(words[j] for j in active)))
    assert not remaining and sum(d for _,d,_ in ans) == (1 << len(words))-1
    assert len(ans)*len(maps) == fixed
    return tuple(ans)


def fractional(words):
    """One block per position may have positive mass. Optimization by enumeration.

    For each choice, the rational LP dual and primal are both verified by price.
    Zero weights are allowed. This is not the relaxation charging only total
    edge weight per color.
    """
    L = check_words(words)
    best = F(0)
    arg = ()
    for pick in product(*(sorted(set(col)) for col in zip(*words))):
        hit = tuple(tuple(int(p == b) for p,b in zip(pick,w)) for w in words)
        val, x, s, _ = price(hit,(1,)*L)
        assert val is not None and F(sum(x),s) == val
        if val > best:
            best = val
            arg = tuple((j,k,F(v,s)) for j,(k,v) in enumerate(zip(pick,x)) if v)
    assert len(arg) <= min(L,len(words))
    assert sum(v for j,k,v in arg) == best
    assert max(sum(v for j,k,v in arg if w[j] == k) for w in words) == 1
    return best, arg


def limiting(t, q):
    assert F(0) < t < F(1) and q >= 1
    return t - min(t,1-t)*(1-1/F(q))


def witnesses(words, R, t, tau, choice):
    """At most K rows at the predicted boundary. For K>=2, two always
    suffice when tau<=2. At t<1/2 use only with two available rivals.
    """
    L = check_words(words)
    t = F(t)
    assert 0<t<1 and (t >= F(1,2) or R == 2)
    assert all(max(w)<=R for w in words)
    charge = min(t,1-t)
    if len(words)==1:
        return (column(t,[{}]*L,R),)
    if tau<=2:
        j = next(j for j in range(L) if words[0][j] != words[1][j])
        return tuple(column(t,[{w[j]:charge} if j==k else {} for k in range(L)],R)
                     for w in words[:2])
    marked = {j:b for j,b,_ in choice}
    return tuple(column(t,[{marked[j]:charge} if j in marked and marked[j]!=w[j] else {}
                           for j in range(L)],R) for w in words)


def compressed(words,R,t,marks):
    """Only one row per mark, including K>n. At a row's own mark leave
    *all* advantages t. A word missing every mark can use any of the rows.
    """
    L = check_words(words)
    t = F(t)
    assert len(dict(marks)) == len(marks) >= 1
    assert all(any(w[j]==b for w in words) for j,b in marks)
    assert max(sum(w[j]==b for j,b in marks) for w in words) <= 1
    return tuple(column(t,[{dict(marks)[k]: min(t,1-t)}
                            if k!=j and k in dict(marks) else {}
                            for k in range(L)],R) for j,b in marks)


def verify_witness(words, R, bank, t, u):
    """Test actual categorical inequalities, not just projected scores."""
    assert 1<=len(bank)<=len(words)
    return certify(words,R,bank,t,u)


def prefix_cost(order, hit, t):
    """Independent shortfall enumeration via capacities on each prefix.

    For s ordered comparisons the total excess mass on that prefix is at
    most 1-t, at most t per missed rival, zero on the required one.
    """
    return tuple((s*t-min(1-t,t*(s-int(hit in order[:s]))))/s
                 for s in range(1,len(order)+1))


@lru_cache(maxsize=32768)
def game(rows):
    assert rows and rows[0]
    # Remove duplicate costs and rows dominated in a maximizing game.
    keep = tuple(a for a in rows if not any(
        a!=b and all(u<=v for u,v in zip(a,b)) for b in rows))
    val = price(keep,(1,)*len(keep[0]))[0]
    assert val is not None and val>0
    return 1/val


def ordered(words,t,small=True):
    """Minimize worst projected coverage over all ordered-prefix mixtures.

    For n>=K, all active comparisons may be used. For each smaller support
    bound predeclared in ROWSLICE, test every admissible support separately.
    Returns the projected lower bound, which need not always be attainable.
    No packing or prediction function is used inside this routine.
    """
    L = check_words(words)
    t = F(t)
    active = [tuple(sorted(set(col))) for col in zip(*words)]
    sizes = tuple(map(len,active))
    total = sum(sizes)
    budgets = set(range(1,min(L,len(words))+1)) if small else set()
    budgets.add(total)
    best = {b:F(2) for b in budgets}
    choices = []
    for lengths in product(*(range(w+1) for w in sizes)):
        if sum(lengths) in budgets:
            choices.append((sum(lengths),tuple(k for j,m in enumerate(lengths)
                               for k in range(sum(sizes[:j]),sum(sizes[:j])+m))))
    for order in product(*(tuple(permutations(z)) for z in active)):
        matrix = tuple(tuple(x for line,hit in zip(order,w)
                             for x in prefix_cost(line,hit,t)) for w in words)
        for budget,ids in choices:
            rows = tuple(sorted({tuple(c[i] for i in ids) for c in matrix}))
            if budget==1:
                level = max(c[0] for c in rows)
            else:
                level = game(rows)
            best[budget]=min(best[budget],level)
    assert all(0<x<=t for x in best.values())
    return best[total], best


def layer(L,r):
    return tuple(tuple(1 if j in I else 2 for j in range(L))
                 for I in combinations(range(L),r))


def channel(t):
    t = F(t)
    assert 0<t<1
    return (1-t)/2,min(F(1,2),1-t)


def incidence_cost(L,r,t):
    a,b = channel(t)
    return 1-2*(a*r+b*(L-r))/L


def diagonal(L,r,t):
    """One low coordinate. Uniformly mix the rows indexed by the r-set."""
    a,b = channel(t)
    low = b-r*(b-a)
    assert low>=0
    return tuple(literal_row([low if i==j else b for j in range(L)])
                 for i in range(L))


def spikes(L,r,t):
    """One nonzero coordinate. Feasible when cL <= 1."""
    a,b = channel(t)
    c = a*r + b*(L-r)
    assert c<=1
    return tuple(literal_row([c if i==j else F(0) for j in range(L)])
                 for i in range(L))


def literal_row(z):
    """Target mass 1-z, first rival z, second rival 0 at each position."""
    assert all(0<=v<=1 for v in z)
    return tuple(x for v in z for x in (1-2*v,1-v))
