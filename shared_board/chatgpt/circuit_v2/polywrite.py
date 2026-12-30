"""POLYWRITE. Interval certificates for exact independent writes, finite atoms.

A solver proposes primal/dual witnesses. All radius decisions are rechecked
against directed enclosures of the individual scores, using integer products,
an explicit correction from the old positive margin, and rational division.
"""
from fractions import Fraction as F
from hashlib import sha256
from math import ceil, floor
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import foothold_lp as lp
from rowload_proof import SCALE, UNIT, TOL, enclose, weights

QUANT = 1 << 34
G = 12


def fractional(d, h, bland=False):
    """Maximise h dot x subject to d.T @ x <= 1, x nonnegative.

    Start at zero. The prices of the identity slacks are the dual. For m>0
    all feasible x satisfy sum(x) <= 1/m. No numerical pivot is trusted as
    evidence of optimality by itself.
    """
    n, k = d.shape
    if h.shape != (n,) or not np.isfinite(d).all() or not np.isfinite(h).all():
        raise ValueError("bad shape or operand")
    t = np.zeros((k+1, n+k+1), dtype=np.float64)
    t[:k, :n] = d.T
    t[:k, n:n+k] = np.eye(k)
    t[:k, -1] = 1.
    t[k, :n] = -h
    basic = np.arange(n, n+k)
    for step in range(1001):
        costs = t[k, :-1]
        neg = np.flatnonzero(costs < -1.e-11)
        if not len(neg):
            raw = np.zeros(n+k)
            raw[basic] = t[:k, -1]
            return np.maximum(raw[:n], 0.), np.maximum(costs[n:], 0.), step
        col = neg[0] if bland else costs.argmin()
        v = t[:k, col]
        idx = np.flatnonzero(v > 1.e-12)
        if not len(idx):
            break
        quot = t[idx, -1]/v[idx]
        choices = idx[quot <= quot.min()+1.e-13]
        row = choices[basic[choices].argmin()]
        pivot = t[row]/t[row, col]
        t -= t[:, col, None]*pivot[None, :]
        t[row] = pivot
        basic[row] = col
    if not bland:
        return fractional(d, h, True)
    raise ArithmeticError("no radius candidate")


def radius_box(bounds, h, old_lo, x, y):
    """Enclose 1/(1+optimal objective) in UNIT ticks.

    old_lo is a proved strictly positive lower bound in UNIT ticks from
    an independent enclosure for the old bank. The implied dual correction
    uses its witness without ever normalising a possibly infeasible solution.
    """
    a, b = bounds
    if not (old_lo > 0 and a.dtype == b.dtype == np.int64 and
            a.shape == b.shape == (len(h), len(y)) and len(x) == len(h)
            and np.all(a <= b) and a.min() >= -13*SCALE and b.max() <= 13*SCALE):
        raise ValueError("bad game or old witness")
    if h.dtype != np.int64 or h.min() < -G or h.max() > G:
        raise ValueError("require integral bounded harms")
    if h.max() <= 0:
        raise ValueError("no harmful atom in this program")
    if (not np.isfinite(y).all() or y.min() < 0 or y.max() > 10**5 or
            not np.isfinite(x).all() or x.min() < 0 or x.sum() <= 0):
        raise ValueError("invalid proposal")
    direction = weights(x/x.sum())
    # For any p, h.p / max(p.D) is a feasible objective when h.p is positive.
    z = int((direction @ b).max())
    if z <= 0:
        raise ArithmeticError("positive old bound violated")
    lower = F(max(0, int(direction @ h))*SCALE, z)
    # An approximate dual need not be feasible. Add a nonnegative multiple of
    # the old query. Products can be large here. Use Python integers.
    w = [floor(float(v)*QUANT) for v in y]
    active = [(j, val) for j, val in enumerate(w) if val]
    miss = max(int(t)*SCALE*QUANT - sum(int(row[j])*v for j, v in active)
               for row, t in zip(a, h))
    upper = F(sum(w), QUANT)+F(max(0, miss)*UNIT, SCALE*QUANT*int(old_lo))
    if lower > upper:
        raise ArithmeticError("bad objective enclosure")
    left = floor(UNIT/(1+upper))
    right = ceil(UNIT/(1+lower))
    if not 0 <= right-left <= TOL:
        raise ArithmeticError("wide radius interval")
    return left, right, (direction.tolist(), w)


def solve_radius(d, bounds, old_lo, harm):
    if harm.max() <= 0:
        # Convention for a single benign atom. Cannot be worst if at least
        # one genuinely harmful candidate is present.
        return UNIT, UNIT, ([], []), 0
    for bland in (False, True):
        x, y, steps = fractional(d, harm, bland)
        try:
            return (*radius_box(bounds, harm, old_lo, x, y), steps)
        except ArithmeticError:
            if bland:
                raise
    raise AssertionError


def postbounds(bounds, c, h):
    """Enclose c*D - (1-c)*h. c is a binary32 retention in [0,1]."""
    a, b = bounds
    if (c.ndim != 1 or c.dtype != np.float32 or
            not (0 <= c.min() <= c.max() <= 1) or h.dtype != np.int64 or
            a.shape != (len(h), len(c)) or a.dtype != b.dtype or a.dtype != np.int64 or
            b.shape != a.shape or h.min() < -G or h.max() > G or
            a.min() < -13*SCALE or b.max() > 13*SCALE or (a > b).any()):
        raise ValueError("invalid carry or bounds")
    t = h[:, None]*SCALE
    # Integers before multiplication are exact. Below 2^32 the two binary64
    # operations have combined error < 0.000002 scaled units. Enlarge by 1.
    coef = c.astype(np.float64)[None, :]
    lo = np.floor((a+t)*coef-t).astype(np.int64)-1
    hi = np.ceil((b+t)*coef-t).astype(np.int64)+1
    return lo, hi


def rate_margin(d, bounds, c, harm):
    game = d*c.astype(np.float64)-(1-c.astype(np.float64))*harm[:, None]
    q, p, *_ = lp.solve(game)
    interval = enclose(postbounds(bounds, c, harm), q, p)
    return (*interval, (weights(q).tolist(), weights(p).tolist()))


def harms(values, y):
    """The finite input dictionary, through the first target stop."""
    if values.ndim != 2 or values.shape[1] < 189 or y.shape != (7,):
        raise ValueError("bad dictionary")
    n = int(np.flatnonzero(y == 26)[0])+1
    h = values[:, :189].reshape(len(values), 7, 27)[:, :n]
    assert np.all((h == 0) | (h == 1)) and np.all(h.sum(-1) == 1)
    # Use signed values even if callers hold unsigned one-hot vectors.
    t = h.astype(np.int64)
    harm = G*(t-t[:, np.arange(n), y[:n]][:, :, None])
    return harm[:, np.arange(27) != y[:n, None]]


def probe(d, bounds, carry, hr, low, high):
    """Return endpoints for blind/common-rate, adaptive and actual caps."""
    assert 0 < low <= high < (G+1)*UNIT
    atoms = np.unique(hr, axis=0)
    fixed = atoms.max(0)
    assert fixed.max() > 0
    collection, widths, margins, steps = [], [], [], []
    for vec in [*atoms, fixed]:
        le, ri, proof, n = solve_radius(d, bounds, low, vec)
        lo, hi, rates = rate_margin(d, bounds, carry, vec)
        widths.append((le, ri))
        margins.append((lo, hi))
        steps.append(n)
        collection.append((proof, rates))
    def minimum(scores):
        return min(u for u, _ in scores[:-1]), min(v for _, v in scores[:-1])
    base_l = low*UNIT//(G*UNIT+low)
    base_h = ceil(F(high*UNIT, G*UNIT+high))
    fixed_l, fixed_h = widths[-1]
    adapt_l, adapt_h = minimum(widths)
    blind_l, blind_h = margins[-1]
    after_l, after_h = minimum(margins)
    assert base_l <= fixed_h and fixed_l <= adapt_h and base_l <= adapt_h
    assert blind_l <= after_h
    proof_hash = sha256(repr(collection).encode("ascii")).hexdigest()
    return dict(atoms=len(atoms), base_l=base_l, base_h=base_h,
                fixed_l=fixed_l, fixed_h=fixed_h, adapt_l=adapt_l, adapt_h=adapt_h,
                blind_l=blind_l, blind_h=blind_h, after_l=after_l, after_h=after_h,
                pivots=max(steps), digest=proof_hash)
