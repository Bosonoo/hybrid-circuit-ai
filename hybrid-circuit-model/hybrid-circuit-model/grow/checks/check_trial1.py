"""Independent checks on the saved Trial 1 weights (read-only: writes nothing next to the trial)."""
import json
import sys

import numpy as np

SRC_DIR = sys.argv[1]
sys.path.insert(0, SRC_DIR)
import grow_tone_trial as g  # noqa: E402

topo = g.build_grown_topology()
circ = g.GrownCircuit(topo)
p = {k: v for k, v in np.load(SRC_DIR + r"\grow_tone_trial_weights.npz").items()}
CFG = g.CFG
M1, M2 = topo.roles["M1"], topo.roles["M2"]
out = {}


def stream(B, K, dur, seed, dt, amp_scale=1.0):
    """Same RNG order as eval_tone_stream (noise-free), with a free step size and loudness."""
    rng = np.random.default_rng(seed)
    cmds = [[str(rng.choice(g.CMD_LIST)) for _ in range(K)] for _ in range(B)]
    onsets = [[CFG.warm + g.SPACING * k for k in range(K)] for _ in range(B)]
    duration = CFG.warm + g.SPACING * K + 0.3
    steps = int(round(duration / dt))
    t_mid = (np.arange(steps) + 0.5) * dt
    tone = np.zeros((B, steps))
    for b in range(B):
        for k in range(K):
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.9, 1.1)) * amp_scale
            tone[b] += g.make_tone_burst(cmds[b][k], t_mid, onsets[b][k], dur=dur, phase=ph, amp=amp)
    v = g.initial_grown_states(circ, B, rng)
    traj = np.empty((B, steps + 1, topo.n))
    traj[:, 0] = v
    u0 = np.zeros((B, 2))
    for s in range(steps):
        v = g.exact_step(circ, p, v, np.concatenate([u0, tone[:, s:s + 1]], axis=-1), dt)
        traj[:, s + 1] = v
    summ = g.summarise(g.score_commands(circ.levels(traj), cmds, onsets, dt=dt))
    # direct memory-node shift per command (volts), signed so + = intended direction
    dm = {c: [] for c in g.CMD_LIST}
    for b in range(B):
        for k in range(K):
            i0 = int(round((onsets[b][k] - 0.01) / dt))
            i1 = int(round((onsets[b][k] + dur + 0.15) / dt))
            c = cmds[b][k]
            node = M1 if c[0] == "0" else M2
            sgn = -1.0 if c[1] == "0" else 1.0
            dm[c].append(sgn * (traj[b, i1, node] - traj[b, i0, node]))
    return summ, {c: round(float(np.mean(x)) * 1000, 1) if x else None for c, x in dm.items()}


def brief(s):
    return dict(strict=round(s["direction"], 3), right_way=round(s["right_way"], 3),
                indep=round(s["independence"], 3), l1_med=round(s["line1"]["median_move_pct"], 2),
                l2_med=round(s["line2"]["median_move_pct"], 2))


print("A/B step size (clean 120 ms, seed 1001; saved JSON says strict 0.8646)", flush=True)
for dt in (0.001, 0.0005, 0.00025):
    s, dm = stream(24, 4, 0.12, 1001, dt)
    out[f"dt_{dt}"] = dict(brief(s), dM_mV=dm)
    print(" dt", dt, out[f"dt_{dt}"], flush=True)

print("C loudness (dt 1 ms)", flush=True)
for sc in (0.5, 0.7, 1.4, 2.0):
    s, dm = stream(16, 4, 0.12, 1001, 0.001, amp_scale=sc)
    out[f"amp_x{sc}"] = dict(brief(s), dM_mV=dm)
    print(" amp x", sc, out[f"amp_x{sc}"], flush=True)


def single(freqs, dur=0.12, amp=1.0, noise=0.0, dt=0.001, total=1.2, seed=5):
    """One burst per row at t = warm; returns (dM1, dM2) in mV minus a silent control row."""
    rng = np.random.default_rng(seed)
    B = len(freqs) + 1
    on = CFG.warm
    steps = int(round((on + total) / dt))
    t_mid = (np.arange(steps) + 0.5) * dt
    tone = np.zeros((B, steps))
    for b, f in enumerate(freqs):
        if f:
            tone[b] = g.make_tone_burst("00", t_mid, on, dur=dur, amp=amp, freq_scale=f / g.TONE_FREQS["00"])
        if noise:
            tone[b] += rng.normal(0.0, noise, steps)
    v = g.initial_grown_states(circ, B, rng)
    v[:] = v[0]  # identical start in every row so the control subtracts cleanly
    i0 = int(round((on - 0.01) / dt))
    v_at = None
    u0 = np.zeros((B, 2))
    for s in range(steps):
        if s == i0:
            v_at = v.copy()
        v = g.exact_step(circ, p, v, np.concatenate([u0, tone[:, s:s + 1]], axis=-1), dt)
    d = (v - v_at)[:, [M1, M2]] * 1000
    return [(round(float(x[0] - d[-1, 0]), 1), round(float(x[1] - d[-1, 1]), 1)) for x in d[:-1]]


print("D frequency sweep, 120 ms burst: (dM1, dM2) mV", flush=True)
fr = [8, 12, 18, 27, 40, 60, 85, 125, 180, 260, 400]
out["freq_sweep"] = dict(zip(map(str, fr), single(fr)))
print(" ", out["freq_sweep"], flush=True)

print("F duration: (dM1, dM2) mV for 18/40/85/180 Hz", flush=True)
for dur in (0.05, 0.08, 0.12, 0.18, 0.30):
    out[f"dur_{dur}"] = single([18, 40, 85, 180], dur=dur)
    print(" ", dur, out[f"dur_{dur}"], flush=True)

print("E noise only, no tone, 3 s: (dM1, dM2) mV vs silent control", flush=True)
for ns in (0.10, 0.25, 0.50):
    out[f"noise_only_{ns}"] = single([0, 0, 0, 0], noise=ns, total=3.0)
    print(" ", ns, out[f"noise_only_{ns}"], flush=True)

print(json.dumps(out))
