"""R3K. Compare a fresh toy CSV to the supplied one and test post-write reset.

No training or downloads. Use with two CSVs, or --numerics for the new
part alone. Output contains no paths or identifying details.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def advance(old, value, write, reset, dt=1.0):
    """Fraction of one simultaneous reference beat with all drives held fixed.

    The post-write reset goes to 1/2.  Loss of old state is the sum of
    surviving write and reset.  Keep their ratio fixed as elapsed time varies.
    The incoming write argument already includes the previous address.
    """
    if dt < 0:
        raise ValueError("negative time")
    if dt == 0:
        return old.copy()
    send = (1 - reset) * write
    loss = send + reset
    with np.errstate(divide="ignore"):
        share = -np.expm1(dt * np.log1p(-np.minimum(loss, 1.0)))
    factor = np.divide(share, loss, out=np.zeros_like(share), where=loss > 0)
    return old + factor * (send * (value - old) + reset * (0.5 - old))


def check(seed):
    rnd = np.random.default_rng(seed)
    z = rnd.random((24, 4, 64, 24))
    v = rnd.random((24, 4, 1, 24))
    a = (rnd.dirichlet([0.06] * 64, (24, 4)) * rnd.random((24, 4, 1)))[..., None]
    r = rnd.random((24, 4, 1, 1))
    a[:4] = np.array([0., 1., 1., 0.])[:, None, None, None]
    r[:4] = np.array([0., 0., 1., 1.])[:, None, None, None]
    reference = (1 - r) * (z + a * (v - z)) + r * 0.5
    full_err = independent_err = 0.0
    bounds = [1., 0.]
    for parts in [[1.], [0., 1., 0.], [0.1] * 10, rnd.dirichlet(np.ones(37))]:
        proposed = control = z
        for dt in parts:
            proposed = advance(proposed, v, a, r, dt)
            aw, rw = 1 - (1 - a)**dt, 1 - (1 - r)**dt
            control = (1 - rw) * (control + aw * (v - control)) + rw * 0.5
            bounds = [min(bounds[0], float(proposed.min())), max(bounds[1], float(proposed.max()))]
        full_err = max(full_err, float(np.abs(reference - proposed).max()))
        independent_err = max(independent_err, float(np.abs(reference - control).max()))
    return dict(seed=seed, combined=full_err, separate=independent_err, bounds=bounds,
                passed=bool(0 <= bounds[0] <= bounds[1] <= 1 and full_err <= 1e-12
                            and independent_err > 0.001))


def compare(first, second):
    def load(path):
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            rows = list(reader)
        items = {tuple(row[:4]): [float(x) for x in row[4:]] for row in rows}
        assert len(rows) == len(items) == 80
        return header, items
    h1, ref = load(first)
    h2, run = load(second)
    assert h1 == h2 and ref.keys() == run.keys()
    errors = np.max([np.abs(np.subtract(ref[k], run[k])) for k in ref], axis=0)
    return dict(rows=len(run), max_errors=errors.tolist(),
                passed=bool(max(errors[:4]) <= 1e-5 and errors[4] <= 1e-12),
                columns=h1, fresh=[list(k) + run[k] for k in run])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--numerics", action="store_true")
    p.add_argument("--reference", type=Path)
    p.add_argument("--fresh", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = dict(seeds=[check(s) for s in (1, 2, 3)], numpy=np.__version__)
    if not args.numerics:
        result["probe"] = compare(args.reference, args.fresh)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n", encoding="utf-8", newline="\n")
