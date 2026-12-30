"""Re-enclose a simplex game on a float32 bank with integer arithmetic.

The solver only proposes witnesses. The bounds depend on the two nonnegative
integer weight vectors, their sums and directed rounding of *individual* logits.
"""
import numpy as np

SCALE = 1 << 26
WEIGHT = 1 << 30
UNIT = 100_000_000
TOL = 1000  # margin in UNIT ticks = 1e-5
N, A = 7, 27


def weights(q):
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 1 or not np.isfinite(q).all() or q.min() < 0 or abs(q.sum()-1) > 1e-9:
        raise ValueError("not a probability vector")
    x = np.floor(q*WEIGHT).astype(np.int64)
    if not 0 < x.sum() <= WEIGHT + 2:
        raise ValueError("bad integer weights")
    return x


def directed(bank, truth):
    """Integer lower and upper endpoints of every rival gap times SCALE."""
    b = np.asarray(bank)
    y = np.asarray(truth)
    if (b.dtype != np.float32 or b.ndim != 2 or not 0 < len(b) <= 4096 or
            b.shape[1] < N*A or not np.isfinite(b).all() or b.min() < 0 or b.max() > 1.0001):
        raise ValueError("require nonnegative float32 bank")
    if y.shape != (N,) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= A or 26 not in y:
        raise ValueError("target needs a stop")
    n = int(np.flatnonzero(y == 26)[0]) + 1
    # A float32 times 12 times a power of two is exactly represented in float64.
    z = (b[:, :N*A].astype(np.float64)*(12*SCALE)).reshape(len(b), N, A).transpose(1, 2, 0)[:n]
    l = np.floor(z).astype(np.int64)
    u = np.ceil(z).astype(np.int64)
    take = np.arange(n), y[:n]
    mask = np.arange(A) != y[:n, None]
    return (l[take][:, None, :]-u)[mask], (u[take][:, None, :]-l)[mask]


def enclose(bounds, q, p):
    """Native Python ints for final scaled division. Avoid float sign decisions."""
    a, b = bounds
    x, y = weights(q), weights(p)
    if a.shape != b.shape or a.shape != (len(y), len(x)):
        raise ValueError("wrong witness shape")
    # 13 * 2**26 * (2**30+2) < 2**63. Each partial sum is safe too.
    if (a.dtype != np.int64 or b.dtype != np.int64 or
            a.min() < -13*SCALE or b.max() > 13*SCALE or (a > b).any()):
        raise ValueError("unsafe interval")
    lo = int((a @ x).min())*UNIT // (SCALE*int(x.sum()))
    hi = -((-int((y @ b).max())*UNIT) // (SCALE*int(y.sum())))
    if not 0 <= hi-lo <= 500:
        raise ArithmeticError("witness gap too large")
    return lo, hi


def measured_rate(carry, decimals):
    """Rate strictly ABOVE a rational percentage, avoiding cancellation at 1."""
    num, den = float(carry).as_integer_ratio()
    return 100*(den-num) > int(decimals)*den
