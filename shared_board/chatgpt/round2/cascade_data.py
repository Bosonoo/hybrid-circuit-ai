"""CA1. No story, field or requested task label is supplied to the network."""
from dataclasses import dataclass
import itertools
import numpy as np

BITS = 24
INPUT = 27
BATCH = 96
PAIRS = 768
HALF = 12
HISTORY = 3
DECODE = 3
PANELS = ("S", "L", "Q", "I", "P")
LEVEL = np.float32(1 / np.sqrt(2.0))
RGB = np.eye(3, dtype=np.float32)
ORDERS = np.array(list(itertools.permutations(range(3))), dtype=np.int64)


@dataclass
class Trial:
    x: np.ndarray
    y: np.ndarray
    start: int  # for measurements only
    end: int


def keys(rng, n, related, test):
    # The last bit is set by parity over the other 23. Thus all 24-bit
    # codes, not just complete sequences, have disjoint train/test sets.
    ks = rng.integers(2, size=(n, 5, BITS), dtype=np.int8)
    if related:
        ks[:, 1, :HALF] = ks[:, 0, :HALF]
    ks[:, :, -1] = (ks[:, :, :-1].sum(-1) + int(test)) % 2
    # Reject accidental duplicate keys or a third match to the prefix.
    bad = np.zeros(n, dtype=bool)
    for a,b in itertools.combinations(range(5), 2):
        j = BITS if related and (a,b)==(0,1) else HALF
        bad |= (ks[:, a, :j] == ks[:, b, :j]).all(1)
    if bad.any():
        ks[bad] = keys(rng, int(bad.sum()), related, test)
    return ks


def sensory(ks, value):
    n, m, _ = ks.shape
    a = np.zeros((n, m, INPUT), dtype=np.float32)
    a[:, :, :BITS] = ((2 * ks - 1) / np.sqrt(BITS)) * LEVEL
    a[:, :, BITS:] = RGB[value] * LEVEL
    return a


def timeline(rows, ask, y, gaps, split, pause, extra=False, decode=DECODE):
    # Every pulse has unit norm. Zero current follows an event even if
    # the output has not settled. No additional bias for an unlit tick.
    n = len(ask)
    a,b,c = gaps
    t = [0, 1 + a, 2 + a + b]
    start = t[-1] + c + 1
    if extra:
        t.extend([start, start+2])
        start += 4
    end = start + (1 + pause if split else 0)
    x = np.zeros((end + 1 + decode, n, INPUT), dtype=np.float32)
    for i,k in enumerate(t):
        x[k] = rows[:, i]
    code = (2 * ask - 1).astype(np.float32)
    if split:
        x[start, :, :HALF] = code[:, :HALF] / np.sqrt(HALF)
        x[end, :, HALF:BITS] = code[:, HALF:] / np.sqrt(HALF)
    else:
        x[end, :, :BITS] = code / np.sqrt(BITS)
    return Trial(x, y.copy(), start, end)

def practice(seed, step):
    rng = np.random.default_rng([903103, seed, step])
    n = BATCH
    inds = np.arange(n)
    split = bool(step % 2)
    ks = keys(rng, n, split, False)
    value = rng.integers(3, size=(n, 5))
    perm = ORDERS[rng.integers(6, size=n)]
    rows = sensory(ks, value)
    rows[:, :3] = rows[inds[:, None], perm]
    ask = rng.integers(2 if split else 3, size=n)
    # Batch timing is independent of keys and colours.
    gaps = tuple(int(j) for j in rng.integers(1, 4, size=3))
    pause = int(rng.integers(0, 3))
    return timeline(rows, ks[inds, ask], value[inds, ask], gaps, split, pause)


def challenge(seed, panel):
    assert panel in PANELS
    late = panel != "S"
    rng = np.random.default_rng([790603, seed, int(late)])
    n = PAIRS
    ks = keys(rng, n, late, True)
    value = rng.integers(3, size=(n, 5))
    groups = rng.permutation(n)
    value[:, :2] = ORDERS[groups % 6, :2]
    order = ORDERS[rng.permutation(n) % 6].copy()
    if not late:
        order = ORDERS[2 * ((groups // 6) % 2)].copy()
    assert late or (order[:, 2] == 2).all()
    y = value[:, :2].reshape(-1).copy()
    def repeated(x):
        return np.repeat(x, 2, axis=0)
    pair = repeated(value)
    if not late:
        pair[1::2, :2] = value[:, 1::-1]
    pulses = sensory(repeated(ks), pair)
    pulses[:, :3] = pulses[np.arange(n*2)[:, None], repeated(order)]
    cue = ks[:, :2].reshape(n*2, BITS) if late else repeated(ks[:, 0])
    gap = 24 if panel == "Q" else 2
    return timeline(pulses, cue, y, (1, 2, gap), late,
                    12 if panel == "P" else 1, panel == "I", decode=12)
