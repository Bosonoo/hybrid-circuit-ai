"""Generate the two-leg WRITEBACK lessons without external files.

The original MILEPOST pairing, template, voice and quiet draws are replayed
for their fingerprints. Only the two index pairs enter a training pair.
"""
from collections import Counter, defaultdict
import functools
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grover_cases as c

TRAIN, WATCH, HELD = c.deck()
assert c.seal((TRAIN, WATCH, HELD)) == "ecda3e2ea79fab267cb76b156d87d25a0641dc0f1c0f7b7cdee6df1d934c9db0"
TABLE = {(x, s): y for x, s, y in TRAIN + WATCH + HELD}
UNDO = {(y, s): x for (x, s), y in TABLE.items()}
assert len(UNDO) == len(TABLE) == 529
ARMS = ("named", "implied", "agree", "vary")
PANELS = ("onward", "next")
BRANCHES = ("refer", "name", "redirect")
SWEEPS = ("recall", "visible", "interfere")
RANGE = range(23)
SEEDS = (1, 2, 3)
DRAWS = (
    "d4eeefadcd45d2b69a0d4d85bb3f7809a06b8c5a920e1a53dc6281291dff623f",
    "0198632efc6012de4c99effcdfbadf2ec78c14c7b7a7cf7726270a4fbc2ff91d",
    "24273d179efa841b93888359d9360aadd8c791eb2a1437578d3764408cedad1f",
)
VISITS = (
    "b17c849d97b8470d1a3817a26c221b0b17d777736c8a2f7d10dccdeea6ab384b",
    "12542c0b1489ff4096276e34285a8255d19484e013b55e84f96678a9f6f47bc9",
    "19505162d847a1bde8b82f4bad142c38e362780609af6b9304d0649cfa218439",
)


def original_hash(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def options(part):
    table = defaultdict(list)
    for i, (x, y, m) in enumerate(part):
        for j, (u, v, w) in enumerate(part):
            if m == u and len({x, m, w}) == 3 and y != v:
                table[x, v].append((i, j))
    return table


@functools.lru_cache(3)
def pairs(i):
    assert i in SEEDS
    pool = [p for _, bucket in sorted(options(TRAIN).items()) for p in combinations(bucket, 2)]
    assert original_hash(pool) == "1131ebdc93cf646f5d24f8d7f041e02dacc7eb4cfdcf032d65384c8b78224727"
    assert len(pool) == 9938
    rng = random.Random(2084242 + i)
    picked = rng.sample(pool, 2048)
    conditions = [(fmt, j % 3) for fmt in range(4) for j in range(512)]
    rng.shuffle(conditions)
    turns, jobs = [], []
    for step in range(1024):
        original = (step//3) % 3
        rows = []
        for j in (step*2, step*2 + 1):
            pair = picked[j]
            if rng.random() < .5:
                pair = pair[::-1]
            jobs.append(pair)
            rows += [(p, *conditions[j], step % 3 == original) for p in pair]
        turns.append((original, rows))
    assert original_hash(turns) == DRAWS[i-1]
    assert original_hash([p for job in jobs for p in job]) == VISITS[i-1]
    return tuple(jobs)


@functools.lru_cache(1)
def exams():
    held = options(HELD)
    assert sum(map(len, held.values())) == 488
    main = tuple(p for _, g in sorted(held.items()) for p in g[:len(g)//2*2])
    assert original_hash(main) == "977813e2c309fb2821178e7c3b8a69dba9ee67724e7f5ebede7f9e9546b026d5"
    used = set(main)
    other = defaultdict(list)
    for group in held.values():
        for a, b in group:
            if (a, b) not in used:
                other[HELD[a][1], HELD[b][1]].append((a, b))
    extra = tuple(p for _, g in sorted(other.items()) for p in g[:len(g)//2*2])
    assert original_hash(extra) == "568f1b9b293dddd50634607ad82f40b5fa98dd49410ff6ffb050ff3c5957bc01"
    assert len(main) == 270 and len(extra) == 78 and len(set(main+extra)) == 348
    for p in (main, extra):
        for (a, b), (d, e) in zip(p[::2], p[1::2], strict=True):
            x, y, m = HELD[a]
            u, v, n = HELD[d]
            assert (x == u) == (p is main) and (y == v) == (p is extra)
            assert m != n and HELD[b][1] == HELD[e][1] and HELD[b][2] != HELD[e][2]
    return dict(zip(PANELS, (main, extra), strict=True))


def grid(i):
    rng = random.Random(616310 + i)
    jobs = list(pairs(i))
    for epoch in range(32):
        rng.shuffle(jobs)
        for j in range(0, 2048, 16):
            yield epoch, jobs[j:j+16]


def batch(arm, epoch, jobs):
    """Rows are first card, first target, second card, second target.

    Station targets are zero-based, embedding indices are one-based.
    A card contains no feedback code or target.
    """
    assert arm in ARMS and len(jobs) == 16
    data = []
    for idx, two in enumerate(jobs):
        slot = (epoch + idx) % 4
        refer = arm == "implied" or (arm != "named" and slot % 2 == 0)
        change = arm == "vary" and slot == 3
        for a, (u, v) in enumerate(two):
            x, s, m = TRAIN[u]
            y, t, z = TRAIN[two[a ^ change][1]]
            assert TRAIN[v][1] == t and (y != m) == (TRAIN[v][2] != z) == change
            data.append(((x+1, s+24, 47), m, (0 if refer else y+1, t+24, 47), z))
    return data


def check(agree, vary):
    assert len(agree) == len(vary) == 32
    assert [r[:2] for r in agree] == [r[:2] for r in vary]
    assert Counter(r[2:] for r in agree) == Counter(r[2:] for r in vary)
    assert sum(a != b for a, b in zip(agree, vary, strict=True)) == 8
    for rows in (agree, vary):
        assert sum(r[2][0] == 0 for r in rows) == 16
        for first, m, second, z in rows:
            x, s, _ = first
            y, t, _ = second
            assert TABLE[x-1, s-24] == m
            assert TABLE[m if y == 0 else y-1, t-24] == z


def schedule(i, arm):
    h = hashlib.sha256()
    for epoch, jobs in grid(i):
        if arm in ("agree", "vary"):
            same = batch("agree", epoch, jobs)
            swap = batch("vary", epoch, jobs)
            check(same, swap)
            rows = same if arm == "agree" else swap
        else:
            rows = batch(arm, epoch, jobs)
        h.update(bytes.fromhex(c.seal(rows)))
        yield rows, h.hexdigest()
