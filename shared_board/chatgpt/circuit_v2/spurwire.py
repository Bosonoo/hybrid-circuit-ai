"""SPURWIRE. The closed noise endpoint with m+1 earlier dates and m >= 2.

An exact-rational evaluation of the local rules. Histories are indexed by
their unique positive supports (the continuous realization is in SPURWIRE.md).
No tentative decision is supplied as an ordinary input bit to another site.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product


TWO = ((0, 1), (0, 0), (1, 0), (1, 1), (2, 2))
TAG = ((1, 0, 1), (1, 1, 0), (0, 0, 0), (1, 1, 1),
       (0, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 2, 2))
END = ((1, 2), (0, 1), (2, 2), (0, 2), (2, 0), (1, 0), (2, 1), (1, 1), (0, 0))
EDGES = ((0, 0), (5, 0), (7, 0), (1, 1), (6, 1), (7, 1))
SIGNS = ("++++--", "+----+", "-+-++-")


def label(word, count=3):
    """Private bit zero is the opening marker. Higher bits are marks in order."""
    flags = word >> 1 & ((1 << count) - 1)
    if not word & 1:
        return flags
    return flags & (flags - 1) if flags else 1 << count


def regime(ab):
    # 0 if still untouched, 1 for holder label 1 or 3, 2 for holder label 2.
    a, b, c = ab
    if not (a or b):
        return 0
    return 1 if a == (c == a * b) else 2


def pairs(types):
    """types includes repetitions and omits the default zero label."""
    return sorted(set(combinations((0, 0) + types, 2)))


def all_initial():
    # Every beginning uses the opener and at most six other sites.
    for p, q, r in product(combinations(range(7), 2), repeat=3):
        ab = (int(0 in p), int(0 in q), len(set(p) & set(q)))
        c = (int(0 in r), len(set(p) & set(r)), len(set(q) & set(r)))
        w = [1] + [0] * 6
        h = 0
        for step, (i, j) in enumerate((p, q, r), 1):
            w[i] |= 1 << step
            w[j] |= 1 << step
            h = j if h == i else i if h == j else h
        vs = tuple(sorted(v for v in map(label, w) if v))
        yield ab, c, vs, label(w[h])


@cache
def catalogue():
    out = defaultdict(set)
    for ab, c, vs, h in all_initial():
        out[ab, c].add((vs, h))
    return {u: tuple(sorted(v)) for u, v in out.items()}


def first_two(ab):
    a, b, c = ab
    j = c - a * b
    types = (1,) * (2 - a - j) + (2,) * (2 - (1 - a)*b - j) + (3,) * j
    if not (a or b):
        return types + (4,), 4
    return types, 2 if regime(ab) == 2 else (1 if a else 3)


def after_two(ab, pair):
    # When the opener remains untouched, no other attributes will be needed.
    v, h = first_two(ab)
    if h == 4:
        return int(4 not in pair), ()
    a, b = pair
    u = list(v)
    for w in pair:
        if w:
            u.remove(w)
        u.append(w + 4)
    return int(False), ((tuple(sorted(u)), b + 4 if a == h else a + 4 if b == h else h),)


def relay(ab, t):
    """Two-coordinate date-three table of (adjusted digit, hypothetical idle)."""
    step = (1 + t) if regime(ab) else (1 - t)
    return tuple(tuple((u, 1 - u/2) for u in
                       (d * step if d < 2 else F(2) for d in row)) for row in TWO)


def tag(survives, t):
    """Read one three-date identity again at each intervening date."""
    step = 1 - t if survives else 1 + t
    return tuple(tuple((F(2), 0) if d == 2 else (d*step, 1 - (0 if survives else d*t))
                       for d in row) for row in TAG)


def terminal(ab, t):
    reg = regime(ab)
    change = {uv: 1 if s == "+" else -1 for uv, s in zip(EDGES, SIGNS[reg], strict=True)}
    if not reg:
        change[2, 0] = -1
    out = []
    for i, row in enumerate(END):
        flags = (int(i == 8 or i & 1), int(i >= 4))
        vals = []
        for axis, d in enumerate(row):
            v = d + change.get((i, axis), 0) * t
            b = flags[axis]
            if not reg and i != 8 and axis == 0:
                b = (1 - t)*b + t*(1 - flags[1])
            else:
                b = max(1 - v, min(b, 2 - v))
            vals.append((v, b))
        out.append(tuple(vals))
    return tuple(out)


def term_groups(ab, survives, possibilities):
    if not regime(ab):
        # H = S if S survived, otherwise precisely the retained third mark.
        positive = (8,) if survives else (4, 5, 6, 7)
        return positive, tuple(range(8)) if survives else tuple(range(4))
    (vs, h), = possibilities
    return (h,), tuple(sorted({0, *vs} - {h}))


def idle_average(book, types, x):
    return tuple(row[1] + x*sum(book[i][k][1] - row[1] for i in types)
                 for k, row in enumerate(book[0]))


def term_average(ab, survives, possible, book, x, t):
    if regime(ab):
        return idle_average(book, possible[0][0], x)
    z = 1 + survives
    a = 2*(1 - t)*x + t*(1 - (survives + z)*x) + survives*x
    return a, (z + survives)*x


def send(book, w, on, private):
    return tuple((b + d - 1 if on else b) if private else (d/2 if on else 0)
                 for d, b in book[w])


def binary(bit, on, private):
    return bit if on else int(private)*(1 - bit)


def centered(y, base, x, private):
    return y - base + 2*x if private else 2*y


def read_literal(y, total, x, private):
    """Scaled sum tent. The correct indicator has height x, the other two zero."""
    v = centered(y, 1 - x*total, x, private)/2
    found = [min(x, max(0, 6*(x/2 - abs(v - x*i)))) for i in range(3)]
    assert sum(found) == x and max(found) == x
    return found.index(x)


def match(y, base, book, choices, x, t, private, self_label=None):
    """max over alternatives, min over coordinates. Return the positive support."""
    vals = tuple(centered(q, b, x, private) for q, b in zip(y, base, strict=True))
    level = x*(1 + t)/2
    peaks = defaultdict(int)
    for key, marked in choices:
        subset = marked if self_label is None else (*marked, self_label)
        gap = max(abs(v - x*sum(book[i][k][0] for i in subset))
                  for k, v in enumerate(vals))
        peaks[key] = max(peaks[key], level - gap)
    present = [(k, v) for k, v in peaks.items() if v > 0]
    assert len(present) == 1
    return present[0]


def tail_score(ident, flags, events):
    """Given own three-date identity and later flags, descend the later trades."""
    live = tuple([ident, *flags])
    for step in reversed(events):
        self_flag = live[-1]
        assert self_flag in (0, 1)
        live = live[:-1]
        if self_flag:
            live = tuple(a-b for a, b in zip(step, live, strict=True))
    assert live in ((0,), (1,))
    return 2*live[0] - 1



def literal_flags(word, j):
    return tuple(word >> k & 1 for k in range(4, j+1))


def simulate(words, m, private, noise, extra=0, K=1, slack=0):
    """Simulate all prefix scores. noise[j-1] is a vector of normalized errors.

    Only the environment uses slack, absolute counts and the perturbations.
    An optional multiplicity of permanently inactive sites is evaluated in bulk.
    """
    assert m >= 2 and len(noise) == m+2 and extra >= 0 and K >= 1
    assert sum(w & 1 for w in words) == 1 and len(words) >= 2
    assert all(0 <= w < 2**(m+3) for w in words)
    assert isinstance(K, (int, F)) and isinstance(slack, (int, F))
    x = F(1, len(words) + extra)
    t = min(K*x, F(1, 2))/3
    assert -t/2 <= slack <= 1
    sites = tuple(words) + (0,)*int(extra > 0)

    def channel(j, signals):
        assert sum(w >> j & 1 for w in words) == 2
        assert len(signals) == len(sites)
        assert all(0 <= u <= 1 and isinstance(u, (int, F)) for r in signals for u in r)
        assert len(signals[0]) <= m and len(noise[j-1]) == m
        scale = F(1+int(private), 4)*(1-slack)
        out = []
        for k, r in enumerate(zip(*signals, strict=True)):
            e = noise[j-1][k]
            assert isinstance(e, (int, F)) and abs(e) <= 1
            out.append(x*(sum(r[:len(words)]) + extra*r[-1] + scale*e))
        return tuple(out)

    scores = []
    pub = []
    for j in range(1, 3+int(m >= 3)):
        y = channel(j, [tuple(binary(w >> i & 1, w >> j & 1, private)
                              for i in range(j)) for w in sites])
        obs = tuple(read_literal(q, 2 if k else 1, x, private) for k, q in enumerate(y))
        pub.extend(obs)
        if j == 1:
            owner = 1 if obs[0] else 2
        if j == 2:
            ab = tuple(pub)
            prior, owner = first_two(ab)
        if j < 3:
            scores.append(tuple(x if label(w, j) == owner else -x for w in sites))

    mass = x
    if m == 2:
        book = relay(ab, t)
        y = channel(3, [send(book, label(w, 2), w >> 3 & 1, private) for w in sites])
        options = ((after_two(ab, p), p) for p in pairs(prior))
        (survives, possible), mass = match(
            y, idle_average(book, prior, x), book, options, x, t, private)
    else:
        possible = catalogue()[ab, tuple(pub[3:])]
        survives = int(possible[0][1] == 8)

    pos, neg = term_groups(ab, survives, possible)
    ids = [int(label(w) in pos) for w in sites]
    scores.append(tuple((2*b-1)*mass for b in ids))

    # At each intervening date the sender uses a locally known label,
    # independent of this site's decoded current token score or its sign.
    events = []
    for j in range(4, m+2):
        book = tag(survives, t)
        def line(w):
            on = w >> j & 1
            marks = tuple(binary(b, on, private) for b in literal_flags(w, j-1))
            return send(book, label(w), on, private) + marks
        y = channel(j, [line(w) for w in sites])
        base = (1-x,)*3 if survives else idle_average(book, possible[0][0], x)
        options = ((int(h in p), p) for types, h in possible for p in pairs(types))
        b, certainty = match(y[:3], base, book, options, x, t, private)
        mass = min(mass, certainty)
        sums = tuple(read_literal(v, 2, x, private) for v in y[3:])
        events.append((b, *sums))
        scores.append(tuple(mass*tail_score(u, literal_flags(w, j), events)
                            for w, u in zip(sites, ids, strict=True)))

    # Only the displacements selected by the strong two-date observation
    # enter this final transmission. In particular no weak identity is sent.
    j = m+2
    book = terminal(ab, t)
    base = term_average(ab, survives, possible, book, x, t)

    def last(w):
        on = w >> j & 1
        return send(book, label(w), on, private) + tuple(
            binary(b, on, private) for b in literal_flags(w, j-1))

    y = channel(j, [last(w) for w in sites])
    sums = tuple(read_literal(v, 2, x, private) for v in y[2:])

    def decide(i, w):
        if not w >> j & 1:
            return scores[-1][i]
        options = ((b, (z,)) for b, rows in enumerate((neg, pos)) for z in rows)
        ident, peak = match(y[:2], base, book, options, x, t, private, label(w))
        known = literal_flags(w, j-1)
        partner = tuple(a-b for a, b in zip(sums, known, strict=True))
        return min(mass, peak)*tail_score(ident, partner, events)

    scores.append(tuple(decide(i, w) for i, w in enumerate(sites)))
    return tuple(scores)
