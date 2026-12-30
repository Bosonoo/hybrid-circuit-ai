"""FREEDONOR. Worst-case reuse of complete monitor states. Public data only."""
import argparse
import math
from pathlib import Path
import shutil
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_cases as fc
import factortable_layout as gl
from factortable_grade import identifier
import freedonor_core as opt
import transversal_grade as match


PINS = {
    "runs": "27b2c76ba0e0830c7a318325c5f2841e0d21e27af9b76c1f7dcea125208afc69",
    "trans_letters": "ae0ff6b2c0b2fc2c2dcf0ac3e6a7e1f013f42ae4f3ef5abc682a1f31bfdba6a0",
    "trans_runs": "9e7c26f6bcf87b9b9b4e2ed70a2406058f14c4d5ff056dbbe47b38cd6187b5d1",
    "trans_scores": "7cdc49e18c5941947c16f2040f290b3d02204afaac385f12b765709f1b9fc975"
}
EXTRA = "min", "max"
N = fc.COUNT
CAP = 10800


def build(monitor, target, decisions, direction):
    """Rows index the first donor, columns the second, in monitor order."""
    x, y = np.array(monitor, dtype=int).T[:2]
    label = np.full((N, N), -1, dtype=int)
    for i, j, z in target:
        assert label[i, j] < 0 and 0 <= z < N
        label[i, j] = z
    t = label[x[:, None], y]
    assert decisions.shape == t.shape and np.all((0 <= decisions) & (decisions <= N))
    correct = decisions == t
    assert direction in EXTRA
    binary = correct if direction == "min" else (~correct & (t >= 0))
    row = [np.flatnonzero(x == i) for i in range(N)]
    col = [np.flatnonzero(y == j) for j in range(N)]
    return binary.astype(np.int32), row, col


def check(p, m, r, replies, rowcode, colcode):
    edges = {tuple(e[:2]): k for k, e in enumerate(m)}
    l = [edges[i, y] for i, y in enumerate(gl.decode(rowcode, N))]
    b = [edges[x, j] for j, x in enumerate(gl.decode(colcode, N))]
    def count(target):
        return sum(int(replies[l[i], b[j]]) == z for i, j, z in target)
    return count(p), count(r), len(set(l+b))


def cap(key, panel, direction):
    # Give the main specificity comparisons larger trees.
    if key[3] == 8000 and panel == "p" and direction == "max" and (
            (key[2], key[4]) in (("permute", "random"), ("permute0", "physical"))):
        return 2200
    return 480


def section(key, replies, prior, tick):
    p, m, r = fc.decks(key[0], key[2], final=True)
    header = dict(zip(("table", "seed", "arm", "step", "split"), key, strict=True))
    sizes = [sum(e[side] == k for e in m) for side in (0, 1) for k in range(N)]
    assignments = math.prod(sizes)
    assert assignments > 10**30
    rows = []
    result = dict(**header, assignments=assignments)
    for panel, targets in (("p", p), ("r", r)):
        for direction in EXTRA:
            tick()
            a, g, h = build(m, targets, replies, direction)
            assert [len(d) for d in g+h] == sizes
            limit = cap(key, panel, direction)
            lo, score, x, y, buckets, relax, proof = opt.solve(a, g, h, limit, 32)
            assert buckets + relax <= limit
            rc = gl.code([m[v][1] for v in x])
            cc = gl.code([m[v][0] for v in y])
            wp, wr, used = check(p, m, r, replies, rc, cc)
            got = wp if panel == "p" else wr
            if direction == "min":
                assert got == score
                lower, upper = lo, got
                assert lower <= int(prior[panel+"_min"])
            else:
                assert got == len(targets)-score
                lower, upper = got, len(targets)-lo
                assert upper >= int(prior[panel+"_max"])
            assert 0 <= lower <= upper <= len(targets)
            outname = panel+"_"+direction
            result[outname+"_lo"] = lower
            result[outname+"_hi"] = upper
            rows.append(dict(**header, panel=panel, side=direction, low=lower, high=upper,
                             gap=upper-lower, rows=rc, cols=cc, prefixes=used,
                             w_p=wp, w_r=wr, buckets=buckets, relax=relax, limit=limit, proof=proof))
    return result, rows


def status(lo, hi, threshold):
    assert lo <= hi
    if lo >= threshold:
        return "pass"
    return "counter" if hi < threshold else "open"


def joint(one, p_limit, r_limit, upper=False):
    a = status(one["p_min_lo"], one["p_min_hi"], p_limit)
    if upper:
        b = status(-one["r_max_hi"], -one["r_max_lo"], -r_limit)
    else:
        b = status(one["r_min_lo"], one["r_min_hi"], r_limit)
    k = ("pass" if a == b == "pass" else "counter" if "counter" in (a, b) else "open")
    return a, b, k


def compare(summary):
    rows = {identifier(t): t for t in summary}
    assert len(rows) == len(summary) == 144
    for table in fc.TABLES:
        for seed in fc.STARTS:
            for step in match.STEPS:
                def get(arm, split="physical"):
                    return rows[table, seed, arm, step, split]
                y = get("permute")
                a, b, k = joint(y, 225, 17, upper=True)
                z = dict(table=table, seed=seed, step=step, p_ok=a, r_ok=b, joint=k)
                for arm, side, name, limit in (("permute0","physical","decay",120),
                                               ("permute","random","random",90)):
                    rival = get(arm, side)
                    lo = y["p_min_lo"] - rival["p_max_hi"]
                    hi = y["p_min_hi"] - rival["p_max_lo"]
                    z[name+"_lo"], z[name+"_hi"] = lo, hi
                    z[name] = status(lo, hi, limit)
                z["both90"] = joint(get("rule"), 270, 103)[2]
                yield z


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--elapsed", type=float, default=0, help="prior seconds in this reproduction")
    args = cli.parse_args()
    assert __debug__ and not (args.write and args.reverse)
    now = time.monotonic
    initial = now()
    def tick():
        assert 0 <= args.elapsed and args.elapsed + now() - initial < CAP
        assert shutil.disk_usage(HERE).free > 17*2**30
    tick()
    for k, digest in PINS.items():
        assert gl.pin(k) == digest
    data = match.gather()
    saved = {identifier(q): q for q in gl.load("trans_scores")}
    assert data.keys() == saved.keys()
    jobs = {}
    for key in sorted(data, reverse=args.reverse):
        jobs[key] = section(key, data[key], saved[key], tick)
        if len(jobs) % 12 == 0:
            print("Checked", len(jobs), round(now()-initial, 3), flush=True)
    summary = [jobs[k][0] for k in sorted(jobs)]
    cases = [q for k in sorted(jobs) for q in jobs[k][1]]
    tests = list(compare(summary))
    print("Exact", sum(v["gap"] == 0 for v in cases), "of", len(cases), flush=True)
    for z in tests:
        print(z)
    gl.save("free_scores", summary, args.write)
    gl.save("free_extrema", cases, args.write)
    gl.save("free_tests", tests, args.write)
    assert sum(q.stat().st_size for q in gl.FILES.glob("factortable_free_*.csv")) < 150*2**20
    tick()
    print("Elapsed", round(now()-initial, 3), flush=True)


if __name__ == "__main__":
    main()
