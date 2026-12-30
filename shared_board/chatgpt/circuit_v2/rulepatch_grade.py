"""RULEPATCH. Recreate all statistics from the synthetic prediction archive.

This reducer needs NumPy and ordinary Python, not torch, weights or fitted
probes. Never select a source or a seed based on its outcome.
"""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from statistics import median
import argparse
import shutil
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rulepatch_cases as c
import rulepatch_cover as cover
import factortable_layout as grid

PRE = "rulepatch_"
COUNTS = dict(zip(c.TABLES, (242448, 187235, 9610140), strict=True))
T = (18, 103)
PANEL = ("exceptions", "reserved", "unchanged")
MODES = ("left", "right", "paired", "strict")
N = c.COUNT
D = grid.FIRST-grid.TRAIN


def load(tag):
    return grid.load(PRE+tag)


def run_key(row):
    return (int(row["table"]), int(row["seed"]), row["arm"], int(row["step"]), row["split"])


def issued():
    inputs, hidden, assignments = {}, {}, defaultdict(list)
    tickets, series, starts = {}, {}, {}
    for v in load("tickets"):
        key = (int(v["table"]), int(v["seed"]), v["arm"], int(v["step"]))
        assert key not in tickets and ((len(v["resume"]) == 64) == (key[3] == 2000))
        if key[3] == 0:
            assert v["model"] == starts.setdefault(key[1], v["model"])
        tickets[key] = v["model"]
    assert set(tickets) == {j+(s,) for j in c.order() for s in c.SAVES}
    assert len(set(starts.values())) == 3
    for r in load("curves"):
        key = (int(r["table"]), int(r["seed"]), r["arm"], int(r["step"]))
        assert key not in series
        series[key] = tuple(int(r[k]) for k in ("practice", "monitor", "practice_ties", "monitor_ties"))
    assert set(series) == {j+(s,) for j in c.order() for s in range(0, 32001, 25)}
    for r in load("letters"):
        key = run_key(r)
        assert int(r["stripe"]) == len(assignments[key])
        assignments[key].append(r["choices"])
    for r in load("runs"):
        key = run_key(r)
        assert r["model"] == tickets[key[:-1]]
        assert r["digest"] == c.signature(assignments[key])
        assert r["mask"] == grid.fixed()[key[-1]] and key not in inputs
        snapshot = tuple(r[k] for k in ("model", "hidden", "practice", "monitor", "reserved", "trace"))
        assert snapshot == hidden.setdefault(key[:-1], snapshot)
        gs = c.decks(key[0], key[2], True)
        yy = [grid.decode(r[l], len(panel)) for l, panel in
              zip(("practice", "monitor", "reserved"), gs, strict=True)]
        scored = [sum(x == z[2] for x, z in zip(seq, cells, strict=True))
                  for seq, cells in zip(yy, gs, strict=True)]
        assert tuple(scored[:2]+[arr.count(N) for arr in yy[:2]]) == series[key[:-1]]
        pred = np.array(grid.unpacked(assignments[key], D**2), np.int16).reshape(D, D)
        assert np.array_equal(pred.diagonal(), yy[1])
        inputs[key] = (np.array(sum(yy, []), np.int16), pred)
    assert set(assignments) == set(inputs) == {j+(s, m) for j in c.order()
                                               for s in c.TIMES for m in grid.fixed()}
    return inputs


def paired(x, y, tx, ty):
    assert x.shape == y.shape == tx.shape == ty.shape and x.ndim == 2 and x.shape[0] == x.shape[1]
    left = x == tx
    right = y == ty
    joint = left & right
    clean = ((x.diagonal()[:, None] != tx) & (x.diagonal()[None, :] != tx) &
             (y.diagonal()[:, None] != ty) & (y.diagonal()[None, :] != ty))
    return (left, right, joint, joint & clean), clean


def naming(table, seed, step, decay, split):
    return dict(table=table, seed=seed, step=step, decay=decay, split=split)


def total(weight, event):
    return int(weight[event].sum())


def categories(weight, responses, target, opposite, rule):
    """The counted panel contains only exceptional cells with opposed labels."""
    assert not total(weight, (target == opposite) | (target == rule) | (opposite == rule))
    own = total(weight, responses == target)
    rival = total(weight, responses == opposite)
    default = total(weight, responses == rule)
    tie = total(weight, responses == N)
    other = int(weight.sum())-own-rival-default-tie
    assert other >= 0
    return dict(own=own, rival=rival, rule=default, ties=tie, other=other)


def prepare(table, inputs):
    orig = c.full(table)
    rc = np.array([v[:2] for v in orig], dtype=np.int32)
    index = np.zeros((N, N), np.int32)
    index[rc[:, 0], rc[:, 1]] = np.arange(len(orig))
    monitor = rc[grid.TRAIN:grid.FIRST]
    address = index[monitor[:, 0, None], monitor[None, :, 1]]
    assert address.shape == (D, D)
    rule = np.array([v[2] for v in orig], dtype=np.int16)
    tx, ty = [np.array([v[2] for g in c.decks(table, a, True) for v in g], np.int16)
              for a in c.ARMS[:2]]
    xidx = np.flatnonzero(tx != ty)
    ridx = np.arange(grid.FIRST, grid.END)
    uidx = np.setdiff1d(np.arange(grid.TRAIN), xidx)
    assert xidx.tolist() == list(c.assignment(table)[0])
    assert np.array_equal(tx == rule, ty == rule) and np.array_equal(tx != rule, tx != ty)
    labels = (xidx, ridx, uidx)
    edges = [tuple(x) for x in monitor.tolist()]
    groups = [[tuple(x) for x in rc[q].tolist()] for q in labels[:2]]
    assert list(map(len, labels)) == [23, 114, 277]
    groups_of_three, specs, trials = {}, {}, []
    for step in c.TIMES:
        for decay in (1, 0):
            for split in grid.fixed():
                main = []
                for seed in c.STARTS:
                    (a, x), (b, y) = [inputs[table, seed, v if decay else v+"0", step, split]
                                      for v in ("left", "right")]
                    win, clean = paired(x, y, tx[address], ty[address])
                    first = len(trials)
                    ordinary = (a == tx, b == ty, (a == tx) & (b == ty))
                    trials.extend(win)
                    main.append(first+2)
                    specs[seed, step, decay, split] = (first, clean, ordinary, a, b, x, y)
                groups_of_three[step, decay, split] = main
    return (edges, groups, address, labels, tx, ty, rule, groups_of_three, specs, np.stack(trials))


def panel_scores(tags, joint, labels, address, weight, a, b, x, y, possible):
    for kind, indices in zip(PANEL, labels, strict=True):
        keep = np.isin(address, indices)
        w = keep*weight
        obs = int(w.sum())
        valid = np.bincount(address.ravel(), weights=(w*possible).ravel(), minlength=grid.END)
        per_cell = np.bincount(address.ravel(), weights=(w*joint).ravel(), minlength=grid.END)
        assert np.all(per_cell == np.floor(per_cell)) and np.all(valid == np.floor(valid))
        assert obs == len(indices)*COUNTS[tags["table"]]
        yield dict(**tags, panel=kind, observations=obs, hits=total(w, joint),
                   eligible=total(w, possible), eligible_hits=total(w, joint & possible),
                   eligible_cells=int((valid[indices] > 0).sum()),
                   always=int((per_cell[indices] == COUNTS[tags["table"]]).sum()),
                   never=int((per_cell[indices] == 0).sum()), agree=total(w, (x == y) & (x != N)),
                   tied=total(w, (x == N) | (y == N)),
                   direct_agree=int(((a == b) & (a != N))[indices].sum()),
                   direct_tied=int(((a == N) | (b == N))[indices].sum()))


def analyze(table, inputs, reverse, tick, outputs):
    args = prepare(table, inputs)
    edges, groups, address, labels, tx, ty, rule, triples, specs, wins = args
    h, shared, freq = cover.enumerate_scores(N, edges, groups, wins, T, list(triples.values()),
                                             reverse=reverse, tick=tick)
    n = COUNTS[table]
    assert np.all(h.sum((1, 2)) == n)
    link = c.signature(freq.tolist())
    for (t, decay, split), value in zip(triples, shared, strict=True):
        outputs["shared"].append(dict(table=table, step=t, decay=decay, split=split,
                                      matchings=n, all_three=int(value), frequency=link))
    for (seed, step, decay, split), (first, clean, ordinary, a, b, x, y) in specs.items():
        tags = naming(table, seed, step, decay, split)
        for ix, mode in enumerate(MODES):
            k = first+ix
            hist = h[k]
            direct = ordinary[min(ix, 2)]
            x0, y0, u0 = [int(direct[q].sum()) for q in labels]
            passed = int(hist[T[0]:, T[1]:].sum())
            joint = int(x0 >= T[0] and y0 >= T[1])
            hits = np.argwhere(hist)
            item = dict(**tags, mode=mode, matchings=n, x0=x0, y0=y0, u0=u0, direct=joint,
                        passed=passed, gated=passed*joint)
            for name, axis, sample in [("x", 1, 0), ("y", 0, 1)]:
                counts = hist.sum(axis)
                item[name+"_sum"] = int(counts @ np.arange(len(counts)))
                item[name+"_min"] = int(hits[:, sample].min())
                item[name+"_med"] = cover.cv.quantile(counts.tolist(), 1, 2)
                item[name+"_max"] = int(hits[:, sample].max())
            outputs["scores"].append(item)
            for i, j in hits:
                outputs["hist"].append(dict(**tags, mode=mode, x=int(i), y=int(j),
                                            matchings=int(hist[i, j])))
        out = list(panel_scores(tags, wins[first+2], labels, address, freq, a, b, x, y, clean))
        outputs["cuts"].extend(out)
        for j, name in enumerate(("x_sum", "y_sum")):
            assert out[j]["eligible_hits"] == outputs["scores"][-1][name]
            assert out[j]["hits"] == outputs["scores"][-2][name]
        ex = labels[0]
        weights = freq*np.isin(address, ex)
        for label, answer, z, choice, second in [("left", a, x, tx, ty), ("right", b, y, ty, tx)]:
            nat = categories(np.ones(len(ex), np.int64), answer[ex], choice[ex], second[ex], rule[ex])
            swap = categories(weights, z, choice[address], second[address], rule[address])
            for source, rates in (("ordinary", nat), ("exchange", swap)):
                outputs["errors"].append(dict(**tags, assignment=label, source=source, **rates))
        if step != c.TIMES[-1]:
            continue
        early = specs[seed, c.TIMES[0], decay, split]
        for kind, indices in zip(PANEL, labels, strict=True):
            w = freq*np.isin(address, indices)
            before, after = wins[early[0]+2], wins[first+2]
            early_direct, late_direct = early[2][2][indices], ordinary[2][indices]
            outputs["changes"].append(dict(**tags, panel=kind, observations=int(w.sum()),
                repaired=total(w, ~before & after), lost=total(w, before & ~after),
                direct_repaired=int((~early_direct & late_direct).sum()),
                direct_lost=int((early_direct & ~late_direct).sum())))
    print(table, n, link, flush=True)


def gates(scores):
    sel = {(v["table"], v["seed"], v["step"], v["decay"], v["split"]): v
           for v in scores if v["mode"] == "paired"}
    assert len(sel) == 72
    for t in c.TIMES:
        for table in c.TABLES:
            n = COUNTS[table]
            stats = []
            for seed in c.STARTS:
                main = sel[table, seed, t, 1, "physical"]
                no = sel[table, seed, t, 0, "physical"]
                rnd = sel[table, seed, t, 1, "random"]
                stats.append([F(main["gated"], n), F(main["passed"]-rnd["passed"], n),
                              F(main["passed"]-no["passed"], n)])
            z = [median(row) for row in zip(*stats, strict=True)]
            checks = [int(v >= limit) for v, limit in zip(z, [F(1, 2), F(3, 10), F(3, 10)], strict=True)]
            yield dict(step=t, table=table, median_g=str(z[0]), median_over_random=str(z[1]),
                       median_over_zero=str(z[2]), access=checks[0], partition=checks[1],
                       training=checks[2], all_ok=int(all(checks)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="initial archive only")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--elapsed", type=float, default=0., help="elapsed prior measurement seconds")
    opts = p.parse_args()
    assert __debug__ and not (opts.write and opts.reverse) and 0 <= opts.elapsed < 7200
    t0 = time.monotonic()

    def tick():
        assert time.monotonic()-t0+opts.elapsed < 7200
        assert shutil.disk_usage(HERE).free > 17*2**30

    tick()
    info = issued()
    dest = defaultdict(list)
    for table in c.TABLES:
        analyze(table, info, opts.reverse, tick, dest)
    dest["summary"] = list(gates(dest["scores"]))
    print(dest["summary"])
    for key, rows in sorted(dest.items()):
        grid.save(PRE+key, rows, opts.write, per=6000 if key == "hist" else 1500)
    assert sum(q.stat().st_size for q in grid.FILES.glob("factortable_rulepatch_*.csv")) < 120*2**20
    tick()
    print("Elapsed", time.monotonic()-t0)


if __name__ == "__main__":
    main()
