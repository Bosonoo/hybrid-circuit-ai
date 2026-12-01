"""M2 pass tests: the Goal 1 test suite, run on the exact update.

Usage:
    python tests/test_m2_commands.py runs/m2_all.npz
    python tests/test_m2_commands.py runs/m2_holdout_10.npz   # adds the transfer test
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.circuit import Circuit, build_topology  # noqa: E402
from model.update import reference, simulate  # noqa: E402
from tasks.commands import TaskConfig, initial_states  # noqa: E402
from tasks.streams import COMMANDS, make_events, stream_fn  # noqa: E402

CFG = TaskConfig()
R = CFG.R
M = 0.02 * R          # the plan's pass mark: a command moves its line by at least 2% of range
                      # (training asks for 5%, for headroom)
EPS = CFG.eps * R
LO, HI = CFG.lo * R, CFG.hi * R
DT = 0.001


def load(path):
    s = np.load(path)
    topo = build_topology(seed=int(s["wiring"]))
    circ = Circuit(topo)
    p = {k: s[k].copy() for k in ("w", "a", "b", "c", "k")}
    return circ, p, str(s["holdout"])


def run(circ, p, cmd_lists, time_lists, duration, v0, dt=DT):
    ev = make_events(cmd_lists, time_lists)
    t, traj = simulate(circ, p, v0, stream_fn(ev), duration, dt, "exact")
    return t, circ.levels(traj), traj


def window_mean(levels, t0, t1, dt=DT):
    return levels[:, int(round(t0 / dt)): int(round(t1 / dt)) + 1].mean(1)


def score_events(levels, cmd_lists, time_lists, scored_from=0):
    """Per scored command: valid?, moved the right way by the margin?, other line's change."""
    out = []
    for b, (cmds, times) in enumerate(zip(cmd_lists, time_lists)):
        for c, t in list(zip(cmds, times))[scored_from:]:
            line_sign, way = COMMANDS[c]
            line = 0 if line_sign < 0 else 1
            pre = window_mean(levels[b:b + 1], t + CFG.pre[0], t + CFG.pre[1])[0]
            post = window_mean(levels[b:b + 1], t + CFG.post[0], t + CFG.post[1])[0]
            d = post - pre
            valid = not ((way > 0 and pre[line] > HI) or (way < 0 and pre[line] < LO))
            out.append(dict(cmd=c, valid=valid, moved=bool(way * d[line] >= M),
                            right_way=bool(way * d[line] > 0), step=float(way * d[line]),
                            other=float(abs(d[1 - line])), pre=float(pre[line])))
    return out


def summarise(rows, only=None):
    rows = [r for r in rows if r["valid"] and (only is None or r["cmd"] in only)]
    if not rows:
        return dict(n=0)
    other = np.array([r["other"] for r in rows])
    return dict(n=len(rows),
                direction=float(np.mean([r["moved"] for r in rows])),
                right_way=float(np.mean([r["right_way"] for r in rows])),
                independence=float(np.mean(other <= EPS)),
                other_p95_pct=float(np.percentile(other, 95) / R * 100),
                median_step_pct=float(np.median([r["step"] for r in rows]) / R * 100))


def random_suite(circ, p, rng, B, allowed, n_cmd=6, spacing=0.35):
    cmds = [[str(rng.choice(allowed)) for _ in range(n_cmd)] for _ in range(B)]
    times = [list(0.6 + spacing * np.arange(n_cmd)) for _ in range(B)]
    v0 = initial_states(circ, B, rng)
    dur = 0.6 + spacing * n_cmd + 0.1
    _, lv, _ = run(circ, p, cmds, times, dur, v0)
    return score_events(lv, cmds, times), lv, cmds, times, v0


def main(path):
    circ, p, holdout = load(path)
    allowed = [c for c in COMMANDS if c != holdout]
    rng = np.random.default_rng(1234)
    report = dict(run=str(path), holdout=holdout)
    t0 = time.time()

    # 1. direction, independence, range on fresh random sequences
    rows, lv, cmds, times, v0 = random_suite(circ, p, rng, 48, allowed)
    report["random"] = summarise(rows)
    seg = lv[:, int(0.6 / DT):]
    report["random"]["in_band"] = float(np.mean((seg >= LO - EPS) & (seg <= HI + EPS)))

    # 2. holding: 10 s of quiet after some commands, from a settled circuit
    #    (and, as a harder extra, straight from random charge on every node)
    hb = 12
    hc = [[str(rng.choice(allowed)) for _ in range(3)] for _ in range(hb)]
    ht = [[0.6, 0.95, 1.3] for _ in range(hb)]
    rand0 = initial_states(circ, hb, rng)
    _, _, settle = run(circ, p, [[] for _ in range(hb)], [[] for _ in range(hb)], 5.0, rand0)
    for label, v0h in (("settled", settle[:, -1]), ("random_start", rand0)):
        _, hl, _ = run(circ, p, hc, ht, 1.6 + 10.0, v0h)
        start = window_mean(hl, 1.6, 1.62)
        drift = np.abs(hl[:, int(1.6 / DT):] - start[:, None, :]).max(1)
        report.setdefault("holding", {})[label] = dict(
            drift_max_pct_per_10s=float(drift.max() / R * 100),
            drift_median_pct_per_10s=float(np.median(drift) / R * 100))

    # 3. repeats and reversals, and 4. range edges
    seqs = {"line 1": ["01"] * 6 + ["00"] * 6, "line 2": ["11"] * 6 + ["10"] * 6}
    rr = []
    edge = []
    for name, cmd_list in seqs.items():
        cl = [c for c in cmd_list if c in allowed]
        tl = list(0.6 + 0.35 * np.arange(len(cl)))
        _, l2, _ = run(circ, p, [cl], [tl], tl[-1] + 0.5, initial_states(circ, 1, rng))
        rr += score_events(l2, [cl], [tl])
        edge.append(dict(sequence=name, min=float(l2[0, 600:].min()), max=float(l2[0, 600:].max())))
    report["repeats_reversals"] = summarise(rr)
    report["range_edges"] = dict(lines=edge, overshoot=bool(any(e["max"] > R or e["min"] < 0 for e in edge)))

    # 5. starting levels pushed to the extremes first
    xb = 24
    xc, xt = [], []
    for _ in range(xb):
        push1 = "01" if rng.random() < 0.5 else "00"
        push2 = "11" if rng.random() < 0.5 else "10"
        warm = [c for c in [push1, push2] * 4 if c in allowed]
        sc = [str(rng.choice(allowed)) for _ in range(4)]
        xc.append(warm + sc)
        xt.append(list(0.1 + 0.15 * np.arange(len(warm))) + list(1.4 + 0.35 * np.arange(4)))
    _, xl, _ = run(circ, p, xc, xt, 1.4 + 0.35 * 4 + 0.1, initial_states(circ, xb, rng))
    xr = []
    for b in range(xb):
        nwarm = len(xc[b]) - 4
        xr += score_events(xl[b:b + 1], [xc[b]], [xt[b]], scored_from=nwarm)
    report["extreme_starts"] = summarise(xr)
    report["extreme_starts"]["start_levels_pct"] = [
        float(np.min([r["pre"] for r in xr]) / R * 100), float(np.max([r["pre"] for r in xr]) / R * 100)]

    # 6. step invariance: 1 ms vs 0.5 ms vs the reference solver
    sb = 3
    sc_ = [cmds[i] for i in range(sb)]
    st_ = [times[i] for i in range(sb)]
    dur = st_[0][-1] + 0.4
    v0s = v0[:sb]
    _, l1, _ = run(circ, p, sc_, st_, dur, v0s, dt=0.001)
    _, l05, _ = run(circ, p, sc_, st_, dur, v0s, dt=0.0005)
    sample = np.arange(0, dur + 1e-9, 0.001)
    ev = make_events(sc_, st_)
    lref = circ.levels(reference(circ, p, v0s, stream_fn(ev), sample))
    report["step_invariance"] = dict(
        half_step_pct=float(np.abs(l1 - l05[:, ::2]).max() / R * 100),
        vs_reference_pct=float(np.abs(l1 - lref).max() / R * 100))

    # 7. transfer: the held-out command, never seen in training
    if holdout:
        tr = []
        tb = 32
        tc = [[str(rng.choice(allowed)) for _ in range(5)] for _ in range(tb)]
        for seq in tc:
            for k in rng.choice(5, 2, replace=False):
                seq[k] = holdout
        tt = [list(0.6 + 0.35 * np.arange(5)) for _ in range(tb)]
        _, tl, _ = run(circ, p, tc, tt, 0.6 + 0.35 * 5 + 0.1, initial_states(circ, tb, rng))
        tr = score_events(tl, tc, tt)
        report["transfer"] = summarise(tr, only=[holdout])
        report["transfer_seen_commands"] = summarise(tr, only=allowed)

    report["seconds"] = round(time.time() - t0, 1)
    checks = {
        "Direction >= 99%": report["random"]["direction"] >= 0.99,
        "Independence: other line within 1% of range, >= 95% of commands": report["random"]["independence"] >= 0.95,
        "Holding drift <= 1% of range per 10 s": report["holding"]["settled"]["drift_max_pct_per_10s"] <= 1.0,
        "Range edges: no overshoot": not report["range_edges"]["overshoot"],
        "Repeats and reversals >= 97%": report["repeats_reversals"].get("direction", 0) >= 0.97,
        "Extreme starting levels >= 97%": report["extreme_starts"].get("direction", 0) >= 0.97,
        "Step invariance <= 1% of range": max(report["step_invariance"].values()) <= 1.0,
    }
    if holdout:
        checks["Transfer: unseen command >= 90%"] = report["transfer"].get("direction", 0) >= 0.90
    report["checks"] = checks
    out = Path(path).with_name(Path(path).stem + "_tests.json")
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=1))
    print()
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "runs/m2_all.npz"))
