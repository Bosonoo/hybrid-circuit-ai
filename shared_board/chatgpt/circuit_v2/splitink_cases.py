"""Fixed trips and counterbalanced teaching pairs. No PyTorch dependency."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import hashlib
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factortable_cases as f
import writeback_cases as w

TRIP_COUNTS = {193051: (10176, 447, 105, 42), 507667: (9632, 471, 128, 40),
               820993: (10234, 462, 115, 41)}
SEEDS = (1, 2, 3)
ARMS = ("agree", "vary")
MODELS = ("null", *ARMS)
MASKS = tuple("01234567AB")
PANELS = ("onward", "next")
PREFIX = "v2splitink31"


def order(it, reverse):
    return tuple(reversed(tuple(it))) if reverse else tuple(it)


def jobs():
    return [(k, i) for k in f.TABLES for i in SEEDS]


@lru_cache(3)
def deck(k):
    training, monitor, held = f.decks(k, "rule", True)
    assert len({r[:2] for r in training + monitor + held}) == 529
    return tuple(training), tuple(held)


@lru_cache(9)
def draw(k, i):
    assert i in SEEDS
    train = deck(k)[0]
    pool = [p for _, g in sorted(w.options(train).items()) for p in combinations(g, 2)]
    assert len(pool) == TRIP_COUNTS[k][0]
    rng = random.Random(2084242 + i)
    picked = rng.sample(pool, 2048)
    rng.shuffle([(fmt, j % 3) for fmt in range(4) for j in range(512)])
    return tuple(pair[::-1] if rng.random() < .5 else pair for pair in picked)


@lru_cache(3)
def exams(k):
    held = deck(k)[1]
    buckets = w.options(held)
    first = tuple(p for _, g in sorted(buckets.items()) for p in g[:len(g)//2*2])
    left = defaultdict(list)
    used = set(first)
    for group in buckets.values():
        for a, b in group:
            if (a, b) not in used:
                left[held[a][1], held[b][1]].append((a, b))
    second = tuple(p for _, g in sorted(left.items()) for p in g[:len(g)//2*2])
    assert (sum(map(len, buckets.values())), len(first)//2, len(second)//2) == TRIP_COUNTS[k][1:]
    assert len(set(first+second)) == len(first+second)
    for panel in (first, second):
        for (a, b), (c, d) in zip(panel[::2], panel[1::2], strict=True):
            x, s, y = held[a]
            h, v, m = held[c]
            assert (x == h) == (panel is first) and (s == v) == (panel is second)
            assert y != m and (y, m) == (held[b][0], held[d][0])
            assert held[b][1] == held[d][1] and held[b][2] != held[d][2]
    return dict(zip(PANELS, (first, second), strict=True))


def questions(k, panel):
    held = deck(k)[1]
    return tuple((*held[a], *held[b][1:]) for a, b in exams(k)[panel])


def batch(train, arm, epoch, jobs):
    assert arm in ARMS and len(jobs) == 16
    rows = []
    for j, pair in enumerate(jobs):
        slot = (epoch+j) % 4
        for side, (a, b) in enumerate(pair):
            x, s, m = train[a]
            cross = arm == "vary" and slot == 3
            u, t, y = train[pair[side ^ cross][1]]
            assert train[b][1] == t and (m != u) == (y != train[b][2]) == cross
            rows.append(((x+1, s+24, 47), m, (0 if slot % 2 == 0 else u+1, t+24, 47), y))
    return rows


def check(same, swap):
    assert len(same) == len(swap) == 32
    assert [r[:2] for r in same] == [r[:2] for r in swap]
    assert Counter(r[2:] for r in same) == Counter(r[2:] for r in swap)
    assert sum(a != b for a, b in zip(same, swap, strict=True)) == 8
    assert all(a == b or (a[2][0] > 0 and b[2][0] > 0) for a, b in zip(same, swap, strict=True))
    assert sum(q[2][0] == 0 for q in same) == 16


def schedule(k, i, arm):
    assert arm in ARMS
    train = deck(k)[0]
    h = hashlib.sha256()
    rng = random.Random(616310 + i)
    lessons = list(draw(k, i))
    for epoch in range(32):
        rng.shuffle(lessons)
        for j in range(0, 2048, 16):
            inputs = lessons[j:j+16]
            agree, vary = (batch(train, a, epoch, inputs) for a in ARMS)
            check(agree, vary)
            rows = agree if arm == "agree" else vary
            h.update(bytes.fromhex(f.signature(rows)))
            yield rows, h.hexdigest()
