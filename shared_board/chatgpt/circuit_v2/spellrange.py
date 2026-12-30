"""SPELLRANGE. Exact extrema over a power set of categorical writes.

The target is a non-empty sequence ending in one stop. Length counts prior
letters. Costs use the old matrix D = B/d in probability units. Each run
includes a separate verification on the attaining sparse dictionary.
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coattain as co


def harm(target, word, alphabet=27):
    """target is terminated, word is letters only. Pad with stop."""
    stop = alphabet-1
    assert target[-1] == stop and all(0 <= c < stop for c in (*target[:-1], *word))
    return tuple(int(letter == other) - int(letter == truth)
                 for j, truth in enumerate(target)
                 for letter in [word[j] if j < len(word) else stop]
                 for other in range(alphabet) if other != truth)


def minimal(target, alphabet=27, limit=6):
    """One smallest harm for every attainable mismatch at any required site."""
    stop = alphabet-1
    y = tuple(target[:-1])
    assert alphabet >= 2 and 1 <= len(y) <= limit
    words = set()
    for j, t in enumerate(y):
        for b in range(stop):
            if b != t:
                words.add((*y[:j], b, *y[j+1:]))
        if j:
            words.add(y[:j])
    if len(y) < limit:
        words.update((*y, b) for b in range(stop))
    assert all(1 <= len(v) <= limit and v != y for v in words)
    return tuple(sorted(harm(target, w, alphabet) for w in words))


def envelope(rows):
    return tuple(map(max, zip(*rows)))


class Session:
    """Cache equivalent programs. Restore and check every full-size witness."""
    def __init__(self, b, d):
        assert type(d) is int and d > 0
        self.bank, self.d = tuple(b), d
        self.distinct = tuple(dict.fromkeys(b))
        ix = {row: i for i, row in enumerate(self.distinct)}
        self.map = tuple(ix[row] for row in b)
        self.m = len(self.distinct)
        self.cache = {}
        self.proof = sha256()
        self.calls = self.pivots = 0

    def price(self, h):
        assert len(h) == len(self.bank) and set(h) <= {-1, 0, 1}
        # Choose one maximal-cost coordinate for each distinct coefficient vector.
        which = [-1]*self.m
        for r, j in enumerate(self.map):
            t = which[j]
            if t < 0 or h[t] < h[r]:
                which[j] = r
        hh = tuple(h[i] for i in which)
        if hh not in self.cache:
            self.cache[hh] = co.solve(self.distinct, self.d, hh)
        price, (u, v, t), steps = self.cache[hh]
        full = [0]*len(h)
        for i, a in enumerate(u):
            if a:
                full[which[i]] = a
        cert = tuple(full), v, t
        assert co.check(self.bank, self.d, h, cert) == price
        self.proof.update(repr((h, cert, steps)).encode("ascii"))
        self.pivots = max(steps, self.pivots)
        self.calls += 1
        return price, tuple(i for i, value in enumerate(full) if value)


def strongest(atoms, session):
    """Costs nonnegative because zero is feasible. Discard all-match words."""
    universe = tuple(sorted(set(tuple(a) for a in atoms if max(a) == 1)))
    assert universe and all(sum(v == 1 for v in a) >= 1 for a in universe)
    by_cost = sorted((session.price(a)[0], i) for i, a in enumerate(universe))
    g = (-1,)*len(universe[0])
    best = {}
    count = 0
    subset = []
    for cost, group in groupby(by_cost, key=lambda x: x[0]):
        assert cost > 0
        for _, i in group:
            subset.append(i)
            g = envelope((g, universe[i]))
        lf, active = session.price(g)
        assert lf >= cost > 0
        f, a = 1/(1+lf), 1/(1+cost)
        for name, score in (("difference", a-f), ("quotient", a/f)):
            if name in best and score <= best[name][0]:
                continue
            small = tuple(sorted({next(i for i in subset if universe[i][k] == g[k]) for k in active}))
            assert 1 <= len(small) <= len(session.bank[0])
            best[name] = (score, f, a, small, len(subset))
        count += 1
    # Independent full-size computation on just the sparse witnesses.
    # Do not use the cache, shortcut on joint attainment, or reuse old bases.
    for _, f, a, ids, _ in best.values():
        rows = [universe[j] for j in ids]
        lf = co.solve(session.bank, session.d, envelope(rows))[0]
        la = max(co.solve(session.bank, session.d, row)[0] for row in rows)
        assert (f, a) == (1/(1+lf), 1/(1+la))
    return best, (
        1/(1+session.price(g)[0]), 1/(1+by_cost[-1][0])), count, len(universe)


def mass_test(row, alphabet=27):
    """Number of slots over unit mass and ceiling of largest excess, in 1e-9."""
    excess = over = 0
    for j in range(7):
        v = [float(z).as_integer_ratio() for z in row[j*alphabet:(j+1)*alphabet]]
        scale = max(t for _, t in v)
        s = sum(x*(scale//d) for x, d in v)
        assert all(0 <= x <= d for x, d in v)
        if s > scale:
            over += 1
            excess = max(excess, ((s-scale)*10**9+scale-1)//scale)
    return over, excess


def record(bank, d, target, original, old):
    s = Session(bank, d)
    info = {}
    y = tuple(target[:target.index(26)+1])
    for family, atoms in (("observed", original), ("possible", minimal(y))):
        best, whole, groups, count = strongest(atoms, s)
        if family == "observed":
            assert whole == (F(old["fixed"]), F(old["adapt"]))
            prev = {z: best[z][0] for z in best}
        else:
            assert all(best[z][0] >= prev[z] for z in best)
        info[family+"_groups"] = groups
        info[family+"_count"] = count
        for metric, (_, f, a, ids, size) in best.items():
            prefix = family[0]+metric[0]+"_"
            info[prefix+"f"] = str(f)
            info[prefix+"a"] = str(a)
            info[prefix+"ids"] = "i"+".".join(str(v) for v in ids)
            info[prefix+"size"] = size
    return dict(**info, calls=s.calls, programs=len(s.cache),
                maxsteps=s.pivots, witness=s.proof.hexdigest())
