"""W1 pass tests: the wave circuit on the four commands, run on the exact update.

    python tests/test_w1_waves.py runs/w1_waves.npz
    python tests/test_w1_waves.py designed          # the designer's starting point, untrained

Line 1's brightness (mean voltage) is scored against a range of 0.4; line 2's
rate against the log range from 4 to 20 Hz. "2%" and "1%" below are of those
ranges, as in M2.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.circuit import Circuit  # noqa: E402
from model.update import reference, reference_method, simulate  # noqa: E402
from model.wave import build_wave_topology, designed_wave_params  # noqa: E402
from tasks.streams import COMMANDS, make_events, stream_fn  # noqa: E402
from tasks.waves import WaveConfig, brightness, initial_states, log_rate, top_mean  # noqa: E402

CFG = WaveConfig()
B_RANGE = CFG.b_range
F_RANGE = CFG.f_hi - CFG.f_lo
WIN, SETTLE, SPACING = CFG.win, CFG.settle, CFG.spacing


def load(arg):
    topo = build_wave_topology()
    if arg == "designed":
        return topo, designed_wave_params(topo)
    s = np.load(ROOT / arg)
    return topo, {k: s[k].copy() for k in ("w", "a", "b", "c", "k")}


def features(L, t0, dt):
    """Line 1 brightness and peak, line 2 log rate, over [t0, t0 + WIN). L: (B, T+1, 2)."""
    s, n = int(round(t0 / dt)), int(round(WIN / dt))
    x1, x2 = L[:, s:s + n, 0], L[:, s:s + n, 1]
    b1, _ = brightness(x1)
    pk1, _ = top_mean(x1)
    lf2, ok2, _ = log_rate(x2, CFG.theta2, dt)
    duty1 = (x1 > 0.5 * pk1[:, None]).mean(1)
    return dict(b1=b1, pk1=pk1, lf2=lf2, ok2=ok2, duty1=duty1)


def run(circ, p, cmds, onsets, duration, v0, dt=0.001, method="exact"):
    ev = make_events(cmds, onsets)
    _, traj = simulate(circ, p, v0, stream_fn(ev), duration, dt, method=method)
    return circ.levels(traj)


def score_commands(L, cmds, onsets, dt=0.001):
    rows = []
    for k in range(len(cmds[0])):
        t = np.array([o[k] for o in onsets])
        assert np.allclose(t, t[0])
        pre, post = features(L, t[0] - WIN, dt), features(L, t[0] + SETTLE, dt)
        for b in range(L.shape[0]):
            line = 0 if COMMANDS[cmds[b][k]][0] < 0 else 1
            way = COMMANDS[cmds[b][k]][1]
            ok = bool(pre["ok2"][b] and post["ok2"][b])
            db = (post["b1"][b] - pre["b1"][b]) / B_RANGE
            df = (post["lf2"][b] - pre["lf2"][b]) / F_RANGE if ok else np.nan
            dp = post["pk1"][b] - pre["pk1"][b]
            if line == 0:
                at_edge = (way > 0 and pre["b1"][b] > CFG.b_hi) or (way < 0 and pre["b1"][b] < CFG.b_lo)
                move, other = way * db, abs(df) if ok else np.nan
            else:
                at_edge = (way > 0 and pre["lf2"][b] > CFG.f_hi) or (way < 0 and pre["lf2"][b] < CFG.f_lo)
                move, other = (way * df if ok else np.nan), abs(db)
            rows.append(dict(line=line, at_edge=bool(at_edge), waves=ok and pre["b1"][b] > 0.005,
                             move=float(move), other=float(other), peak=float(abs(dp))))
    return rows


def summarise(rows):
    valid = [r for r in rows if not r["at_edge"] and r["waves"]]
    out = dict(n=len(valid))
    for name, sel in (("line1", 0), ("line2", 1)):
        rr = [r for r in valid if r["line"] == sel]
        moves = np.array([r["move"] for r in rr])
        out[name] = dict(n=len(rr), direction=float(np.mean(moves >= 0.02)), right_way=float(np.mean(moves > 0)),
                         median_move_pct=float(np.median(moves) * 100))
    others = np.array([r["other"] for r in valid])
    out["direction"] = float(np.mean([r["move"] >= 0.02 for r in valid]))
    out["independence"] = float(np.mean(others <= 0.01))
    out["other_p95_pct"] = float(np.nanpercentile(others, 95) * 100)
    out["peak_within_0.01"] = float(np.mean([r["peak"] <= 0.01 for r in valid]))
    out["waves_present"] = float(np.mean([r["waves"] for r in rows]))
    return out


def main(arg):
    topo, p = load(arg)
    circ = Circuit(topo)
    rng = np.random.default_rng(7)
    report = dict(run=arg)
    t_start = time.time()

    # 1) random command sequences
    B, K = 32, 6
    cmds = [[str(rng.choice(list(COMMANDS))) for _ in range(K)] for _ in range(B)]
    onsets = [[CFG.warm + SPACING * k for k in range(K)] for _ in range(B)]
    dur = CFG.warm + SPACING * K + 0.3
    L = run(circ, p, cmds, onsets, dur, initial_states(circ, B, rng))
    report["random"] = summarise(score_commands(L, cmds, onsets))

    # 2) repeats and reversals on one line at a time
    seqs = [["01"] * 3 + ["00"] * 3, ["00"] * 3 + ["01"] * 3, ["11"] * 3 + ["10"] * 3, ["10"] * 3 + ["11"] * 3]
    cmds2 = [s for s in seqs for _ in range(4)]
    onsets2 = [[CFG.warm + SPACING * k for k in range(6)] for _ in cmds2]
    L2 = run(circ, p, cmds2, onsets2, dur, initial_states(circ, len(cmds2), rng))
    report["repeats_reversals"] = summarise(score_commands(L2, cmds2, onsets2))

    # 3) holding: three commands, then 10 s with none
    Bh = 12
    cmds3 = [[str(rng.choice(list(COMMANDS))) for _ in range(3)] for _ in range(Bh)]
    onsets3 = [[CFG.warm + SPACING * k for k in range(3)] for _ in range(Bh)]
    h0 = onsets3[0][-1] + SETTLE
    L3 = run(circ, p, cmds3, onsets3, h0 + 10.0 + WIN + 0.01, initial_states(circ, Bh, rng))
    a, b = features(L3, h0, 0.001), features(L3, h0 + 10.0, 0.001)
    ok = a["ok2"] & b["ok2"]
    drift_b = np.abs(b["b1"] - a["b1"]) / B_RANGE * 100
    drift_f = np.abs(b["lf2"] - a["lf2"])[ok] / F_RANGE * 100
    drift_p = np.abs(b["pk1"] - a["pk1"])
    report["holding"] = dict(brightness_max_pct_per_10s=float(drift_b.max()), brightness_median=float(np.median(drift_b)),
                             rate_max_pct_per_10s=float(drift_f.max()) if ok.any() else None,
                             rate_median=float(np.median(drift_f)) if ok.any() else None,
                             peak_max_change=float(drift_p.max()), waves_after_10s=float(ok.mean()))

    # 4) the continuous state: halve the step, and compare with a fine reference solver
    Bs = 3
    cmds4 = [["01", "11", "00", "10"], ["11", "11", "01", "00"], ["10", "01", "01", "11"]]
    onsets4 = [[CFG.warm + SPACING * k for k in range(4)] for _ in range(Bs)]
    dur4 = CFG.warm + SPACING * 4
    v0 = initial_states(circ, Bs, rng)
    La = run(circ, p, cmds4, onsets4, dur4, v0, dt=0.001)
    Lb = run(circ, p, cmds4, onsets4, dur4, v0, dt=0.0005)
    times = np.arange(int(round(dur4 / 0.001)) + 1) * 0.001
    ev = make_events(cmds4, onsets4)
    Lr = circ.levels(reference(circ, p, v0, stream_fn(ev), times))
    worst = dict(half_step=dict(b=0.0, f=0.0, duty=0.0), reference=dict(b=0.0, f=0.0, duty=0.0))
    for k in range(4):
        t0 = onsets4[0][k] + SETTLE
        fa = features(La, t0, 0.001)
        fb = features(Lb, t0, 0.0005)
        fr = features(Lr, t0, 0.001)
        for key, other in (("half_step", fb), ("reference", fr)):
            worst[key]["b"] = max(worst[key]["b"], float(np.abs(fa["b1"] - other["b1"]).max() / B_RANGE * 100))
            worst[key]["f"] = max(worst[key]["f"], float(np.abs(fa["lf2"] - other["lf2"]).max() / F_RANGE * 100))
            worst[key]["duty"] = max(worst[key]["duty"], float(np.abs(fa["duty1"] - other["duty1"]).max() * 100))
    report["continuous_state"] = dict(reference=reference_method(), worst_pct_of_range=worst)
    report["seconds"] = round(time.time() - t_start, 1)

    r = report["random"]
    rr = report["repeats_reversals"]
    h = report["holding"]
    cs = worst
    checks = {
        "Direction >= 99% (each line moves the right way by >= 2% of its range)": r["direction"] >= 0.99,
        "Independence: other line within 1% of its range, >= 95% of commands": r["independence"] >= 0.95,
        "Line 1 peak voltage within 0.01 per command, >= 95%": r["peak_within_0.01"] >= 0.95,
        "Waves present in every window": r["waves_present"] >= 1.0 and h["waves_after_10s"] >= 1.0,
        "Holding drift <= 1% of range per 10 s (brightness and rate)":
            h["brightness_max_pct_per_10s"] <= 1.0 and (h["rate_max_pct_per_10s"] or 0) <= 1.0,
        "Repeats and reversals >= 97%": rr["direction"] >= 0.97,
        "Continuous state: halving the step or using the reference solver changes features by <= 1% of range":
            max(cs["half_step"]["b"], cs["half_step"]["f"], cs["reference"]["b"], cs["reference"]["f"]) <= 1.0,
    }
    report["checks"] = checks
    print(json.dumps(report, indent=1, default=float))
    print()
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    out = ROOT / "runs" / f"{Path(arg).stem}_tests.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "runs/w1_waves.npz"))
