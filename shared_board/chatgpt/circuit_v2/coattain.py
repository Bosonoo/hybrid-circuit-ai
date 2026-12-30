"""COATTAIN. Exact rational check on directed-threshold evidence.

The LP in scaled units is max h.x subject to B^T x <= d 1 and x >= 0.
B/d is the old margin divided by the positive gain, and h is divided by
that same gain. All LP variables and multipliers here are nonnegative.
Solver outputs are tested directly with the unreduced integer data.
"""
from fractions import Fraction as F
from hashlib import sha256
from math import gcd


def gaps(bank, sequence, alphabet=27):
    """Subtract exact binary probabilities. Stop is the last symbol."""
    m = sequence.index(alphabet-1)+1
    assert all(0 <= k < alphabet for k in sequence[:m]) and len(bank) > 0
    margins = []
    scale = 1
    for row in bank:
        assert len(row) >= alphabet*m
        exact = [float(v).as_integer_ratio() for v in row[:alphabet*m]]
        den = max(d for _, d in exact)
        scale = max(den, scale)
        margins.append((exact, den))
    converted = [[a*(scale//b) for a, b in x] for x, _ in margins]
    diffs = []
    for slot, target in enumerate(sequence[:m]):
        first = slot*alphabet
        for k in range(alphabet):
            if k != target:
                diffs.append(tuple(z[first+target]-z[first+k] for z in converted))
    common = gcd(scale, *(gcd(*x) for x in diffs))
    return tuple(tuple(y//common for y in x) for x in diffs), scale//common


def check(bank, d, h, cert):
    """Exact optimality proof with primal x = u/t and dual y = v/t."""
    u, v, t = cert
    assert len(u) == len(h) == len(bank) and len(v) == len(bank[0])
    assert all(len(row) == len(v) for row in bank)
    assert type(t) is int and t > 0 and all(type(z) is int and z >= 0 for z in (*u, *v))
    assert type(d) is int and d > 0
    ui, vj = [i for i, z in enumerate(u) if z], [j for j, z in enumerate(v) if z]
    assert len(ui) <= len(v)
    for j in range(len(v)):
        assert sum(bank[i][j]*u[i] for i in ui) <= d*t
    for i in range(len(u)):
        assert sum(bank[i][j]*v[j] for j in vj) >= h[i]*t
    assert sum(h[i]*u[i] for i in ui) == d*sum(v)
    return F(d*sum(v), t)


def solve(bank, d, h, bland=False):
    """Scaled primal tableaux. Positive pivot stores the new denominator.

    Rivals with identical old columns in the constraint matrix can share a
    variable. Keep the largest harm and break that tie by smallest index.
    """
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert len(h) == len(bank) and len(bank[0])
    assert all(type(z) is int for row in bank for z in row)
    assert all(type(z) is int for z in h)
    best = {}
    for i, row in enumerate(bank):
        if row not in best or h[best[row]] < h[i]:
            best[row] = i
    ids = sorted(best.values())
    k, n = len(ids), len(bank[0])
    tab = [[bank[i][j] for i in ids]+[int(r == j) for r in range(n)]+[d] for j in range(n)]
    tab.append([-h[i] for i in ids]+[0]*(n+1))
    basic = list(range(k, k+n))
    t = 1
    seen = set()
    for step in range(20001):
        cost = tab[-1][:-1]
        neg = [i for i, z in enumerate(cost) if z < 0]
        if not neg:
            u = [0]*len(bank)
            for j, pos in enumerate(basic):
                if pos < k:
                    u[ids[pos]] = tab[j][-1]
            v = cost[k:]
            g = gcd(t, *u, *v)
            cert = (tuple(x//g for x in u), tuple(x//g for x in v), t//g)
            val = check(bank, d, h, cert)
            assert F(tab[-1][-1], t) == val
            return val, cert, step
        if tuple(basic) in seen:
            if not bland:
                return solve(bank, d, h, True)
            raise ArithmeticError("cyclic tableau under Bland rule")
        seen.add(tuple(basic))
        col = neg[0] if bland else min(neg, key=lambda i: cost[i])
        rows = [j for j in range(n) if tab[j][col] > 0]
        if not rows:
            raise ValueError("unbounded LP, check old margin")
        r = min(rows, key=lambda j: (F(tab[j][-1], tab[j][col]), basic[j]))
        top = tab[r]
        pivot = top[col]
        for j, line in enumerate(tab):
            if r != j:
                left = line[col]
                # Exact minor identity (fraction-free Gauss-Jordan pivot).
                tab[j] = [(a*pivot-b*left)//t for a, b in zip(line, top)]
        basic[r] = col
        t = pivot
    raise ArithmeticError("too many exact pivots")


def proof(bank, d, atoms):
    atoms = sorted(set(tuple(z) for z in atoms))
    h = tuple(map(max, zip(*atoms)))
    assert len(h) == len(bank) and max(h) == 1
    traces = []
    def lp(v):
        value, cert, steps = solve(bank, d, v)
        traces.append((v, value, cert, steps))
        return value, cert
    base, u0 = lp((1,)*len(bank))
    fixed, uf = lp(h)
    active = [i for i, value in enumerate(uf[0]) if value]
    assert active and fixed > 0
    words = [j for j, w in enumerate(atoms) if all(h[i] == w[i] for i in active)]
    if words:
        # y_F majorizes every atom. x_F also achieves the bound for this one.
        index = words[0]
        adaptive = check(bank, d, atoms[index], uf)
    else:
        rates = [lp(w)[0] for w in atoms]
        adaptive = max(rates)
        index = rates.index(adaptive)
    assert base >= fixed >= adaptive > 0
    return dict(values=(1/(1+base), 1/(1+fixed), 1/(1+adaptive)),
                matched=len(words), support=len(active),
                basic=len([i for i in u0[0] if i]), arg=index,
                pivots=max(row[-1] for row in traces), games=len(traces),
                witness=sha256(repr(traces).encode("ascii")).hexdigest())
