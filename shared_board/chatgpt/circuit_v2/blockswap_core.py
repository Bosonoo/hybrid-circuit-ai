"""BLOCKSWAP secondary comparisons. Pure data utilities (no PyTorch)."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_layout as gl

BLOCKS = ("v1", "d1", "v2", "d2")
# For the first output U keep the start of A and the command of B.
# For V interchange a and b in each of these patterns.
SHAPES = {"v1": "abbb", "d1": "abaa", "v2": "bbab", "d2": "aaab"}
PREFIX = "v2blockswap30"


def split(kind):
    chars = SHAPES[kind]
    assert len(chars) == 4 and min(chars.count("a"), chars.count("b")) == 1
    return "".join(c * 32 for c in chars)


def fractions(hidden, cells):
    """Balanced decomposition. All possible donors, distinct indices only.

    The double sums in the difference check directly include the diagonals,
    which contribute zero to the numerator only. The denominator is n^2(n-1).
    """
    n = gl.fc.COUNT
    cells = np.asarray(cells)[:, :2]
    assert sorted(n*cells[:, 0]+cells[:, 1]) == list(range(n*n))
    arr = np.asarray(hidden, dtype=np.float64)
    assert arr.shape == (n*n, 128) and np.isfinite(arr).all()
    aligned = np.empty_like(arr).reshape(n, n, 4, 32)
    aligned[cells[:, 0], cells[:, 1]] = arr.reshape(n*n, 4, 32)

    def energy(x):
        return float(np.square(x).sum(-1).mean())

    doc = {}
    for idx, key in enumerate(BLOCKS):
        raw = aligned[:, :, idx, :]
        x = raw-raw.mean((0, 1))
        first, second = x.mean(1, keepdims=True), x.mean(0, keepdims=True)
        joint = x-first-second
        scale, a, b, c = map(energy, (x, first, second, joint))
        if not scale:
            raise ValueError("zero-energy block")
        assert abs(a+b+c-scale) < 1.e-11*scale
        off = (b+c if key.startswith("v") else a+c)
        # Check the relative variance formula without using projected terms.
        changing = x if key.startswith("v") else np.swapaxes(x, 0, 1)
        diff = energy(changing[:, None]-changing[:, :, None])*n/(n-1)
        assert abs(diff-2.*off*n/(n-1)) < 1.e-10*scale
        doc[key] = dict(squared=energy(raw), centred=scale, start=a, command=b,
                        residual=c, off=off/scale, difference=diff)
        if key == "d1":
            assert diff == 0.
    return doc


def public_record(job, obs):
    return dict(zip(("table", "seed", "arm"), job), **obs)


def switches(predictions, targets, l, r, labels, ref):
    """An observation is a single transplant, not an independent fit."""
    names = tuple(predictions)
    assert names == ("physical", *BLOCKS)
    right = np.stack([predictions[n] == labels[targets] for n in names])
    clean = (ref[l] != labels[targets]) & (ref[r] != labels[targets])
    better = right[0] & ~right[1:].any(0)
    worse = ~right[0] & right[1:].any(0)
    return right, clean, better, worse
