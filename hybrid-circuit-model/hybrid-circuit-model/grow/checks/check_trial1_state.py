"""Does the tone step size depend on where the memory node already sits? (read-only check)"""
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
FREQS = [18, 40, 85, 180, 50, 0]  # last row = silent control
dt, dur = 0.001, 0.12
on = CFG.warm
steps = int(round((on + 0.40) / dt))
t_mid = (np.arange(steps) + 0.5) * dt
tone = np.zeros((len(FREQS), steps))
for b, f in enumerate(FREQS):
    if f:
        tone[b] = g.make_tone_burst("00", t_mid, on, dur=dur, amp=1.0, freq_scale=f / g.TONE_FREQS["00"])
i0 = int(round((on - 0.01) / dt))
u0 = np.zeros((len(FREQS), 2))
print("warm", CFG.warm, "steps", steps, flush=True)
for m1, m2 in ((0.48, 0.33), (0.62, 0.50), (0.76, 0.70)):
    rng = np.random.default_rng(5)
    v = g.initial_grown_states(circ, len(FREQS), rng)
    v[:] = v[0]
    v[:, M1], v[:, M2] = m1, m2
    for s in range(steps):
        if s == i0:
            v_at = v.copy()
        v = g.exact_step(circ, p, v, np.concatenate([u0, tone[:, s:s + 1]], axis=-1), dt)
    d = (v - v_at)[:, [M1, M2]] * 1000
    d = d - d[-1]
    print(f"M1={v_at[0, M1]:.3f} M2={v_at[0, M2]:.3f} at onset | (dM1, dM2) mV:",
          {str(f): (round(float(x[0]), 1), round(float(x[1]), 1)) for f, x in zip(FREQS[:-1], d[:-1])}, flush=True)
