"""Score all 10,039,823 assignments from issued monitor symbols. No refitting."""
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
import factortable_cases as fc
import factortable_layout as gl
from factortable_grade import identifier
import transversal_cover as cover


COUNTS = dict(zip(fc.TABLES, (242448, 187235, 9610140), strict=True))
FRESH = gl.FIRST-gl.TRAIN
STEPS = (8000, 32000)


def gather():
    base = {identifier(r): r for r in gl.load("runs")}
    letters, out = defaultdict(list), {}
    for row in gl.load("trans_letters"):
        h = identifier(row)
        assert int(row["stripe"]) == len(letters[h])
        letters[h].append(row["choices"])
    hidden = {}
    for row in gl.load("trans_runs"):
        h = identifier(row)
        v = base[h]
        assert h not in out and row["model"] == v["model"]
        assert row["digest"] == fc.signature(letters[h])
        assert v["mask"] == gl.fixed()[h[-1]]
        now = row["hidden"], row["reference"], v["monitor"], v["reserved"], v["practice"]
        assert now == hidden.setdefault(h[:-1], now)
        matrix = np.array(gl.unpacked(letters[h], FRESH**2), np.uint8).reshape(FRESH, FRESH)
        assert gl.code(matrix.diagonal()) == v["monitor"]
        out[h] = matrix
    want = {job+(t, s) for job in fc.order() for t in STEPS for s in gl.fixed()}
    assert set(out) == want == set(letters)
    return out


def tableview(table, data, reverse, tick):
    keys = sorted(k for k in data if k[0] == table)
    cells = fc.full(table)
    edges = [v[:2] for v in cells[gl.TRAIN:gl.FIRST]]
    targets = [[v[:2] for v in z] for z in (cells[:gl.TRAIN], cells[gl.FIRST:])]
    rule = np.array([v[2] for v in cells[:gl.TRAIN]+cells[gl.FIRST:]], dtype=np.uint8)
    conditions = []
    for key in keys:
        p, m, r = fc.decks(table, key[2], final=True)
        assert m == cells[gl.TRAIN:gl.FIRST] and r == cells[gl.FIRST:]
        assert [v[:2] for v in p] == targets[0]
        conditions.append([v[2] for v in p+r])
    desired = np.array(conditions, dtype=np.uint8)
    replies = np.stack([data[k] for k in keys])
    baseline = replies.diagonal(axis1=1, axis2=2)
    args = fc.COUNT, edges, targets, desired, baseline, replies
    hist, freq = cover.count_joint(*args, reverse=reverse, cap=1 << 19, tick=tick)
    assert np.all(hist.sum((1, 2)) == COUNTS[table])
    scores = cover.marginals(*args, rule, hist, freq)
    weights = [(i, j, int(v)) for (i, j), v in np.ndenumerate(freq) if v]
    link = fc.signature(weights)
    print("Graph", table, COUNTS[table], len(weights), link, flush=True)
    for i, key in enumerate(keys):
        meta = dict(zip(("table", "seed", "arm", "step", "split"), key, strict=True))
        summary = dict(**meta, **scores[i], counts=link)
        cells = np.argwhere(hist[i])
        rows = [dict(**meta, p=int(p), r=int(r), assignments=int(hist[i, p, r])) for p, r in cells]
        assert sum(q["assignments"] for q in rows) == COUNTS[table]
        yield summary, rows


def compare(data):
    results = {identifier(row): row for row in data}
    for t in STEPS:
        for table in fc.TABLES:
            rows = []
            for seed in fc.STARTS:
                def get(a, split="physical"):
                    return results[table, seed, a, t, split]
                d, no, rnd = get("permute"), get("permute0"), get("permute", "random")
                n = COUNTS[table]
                assert d["matchings"] == no["matchings"] == rnd["matchings"] == n
                rows.append([F(d["discordant"], n),
                             F(d["p_sum"]-no["p_sum"], n*gl.TRAIN),
                             F(d["p_sum"]-rnd["p_sum"], n*gl.TRAIN)])
            vals = list(map(median, zip(*rows, strict=True)))
            gates = [F(1, 2), F(2, 5), F(3, 10)]
            passed = [int(v >= g) for v, g in zip(vals, gates, strict=True)]
            yield dict(table=table, step=t, median_joint=str(vals[0]), decay_diff=str(vals[1]),
                       random_diff=str(vals[2]), joint_ok=passed[0], decay_ok=passed[1],
                       random_ok=passed[2], all_ok=int(all(passed)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--elapsed", type=float, default=0, help="prior seconds in this study replication")
    opts = p.parse_args()
    assert __debug__ and not (opts.write and opts.reverse) and 0 <= opts.elapsed < 7200
    t0 = time.monotonic()

    def tick():
        assert time.monotonic()-t0+opts.elapsed < 7200
        assert shutil.disk_usage(HERE).free > 17*2**30
    tick()
    data = gather()
    summary, hist = [], []
    for table in fc.TABLES:
        for item, rows in tableview(table, data, opts.reverse, tick):
            summary.append(item)
            hist.extend(rows)
        print("Seconds so far", round(time.monotonic()-t0, 3), flush=True)
    gate = list(compare(summary))
    print(gate)
    gl.save("trans_scores", summary, opts.write)
    gl.save("trans_hist", hist, opts.write, per=6500)
    gl.save("trans_summary", gate, opts.write)
    assert sum(q.stat().st_size for q in gl.FILES.glob("factortable_trans_*.csv")) < 235*2**20
    tick()
    print("Elapsed", round(time.monotonic()-t0, 3))


if __name__ == "__main__":
    main()
