"""The wave task (W1): commands retune each line's wave.

    00 / 01   line 1 dimmer / brighter, by pulse width, at the same peak voltage
    10 / 11   line 2 slower / faster pulses

Features of a line over a window, all differentiable:

    brightness   Hann-weighted mean of the line's voltage (pulse width x peak)
    peak         mean of the top 5% of samples (the pulse plateau)
    rate         from the line's upward crossings of a fixed level: their
                 interpolated times are fitted with a straight line whose slope
                 is the period; the rate (Hz) is scored as its logarithm

A sequence has an unscored warm-up with random commands, three scored commands
spaced `spacing` apart, then a quiet hold. Windows are 0.45 s long: the one
before a command, and the one ending at the next command (or the hold).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tasks.streams import COMMANDS, make_events, stream_array


@dataclass
class WaveConfig:
    dt: float = 0.001
    warm: float = 1.4
    spacing: float = 0.7
    n_events: int = 3
    hold_gap: float = 1.0          # seconds between the two hold windows
    win: float = 0.45              # window length
    settle: float = 0.25           # a command's post window starts this long after its onset
    # line 1 brightness, in normalised volts
    b_range: float = 0.4
    b_lo: float = 0.04
    b_hi: float = 0.36
    b_margin: float = 0.02         # 5% of range
    b_cap: float = 0.10
    b_eps: float = 0.004           # 1% of range
    peak_eps: float = 0.01
    peak_min: float = 0.55
    # line 2 rate, in log Hz
    f_lo: float = float(np.log(6.0))
    f_hi: float = float(np.log(20.0))
    f_margin: float = 0.06         # 5% of the log range (about +6% per command)
    f_cap: float = 0.40
    f_eps: float = 0.012           # 1% of the log range (about 1.2%)
    theta2: float = 0.28           # crossing level for line 2's rate
    amp_min: float = 0.30
    allowed: tuple = ("00", "01", "10", "11")
    max_warm_cmds: int = 3
    weights: dict = field(default_factory=lambda: dict(dir=3.0, cap=0.3, ind=0.5, hold=0.5, peak=0.3,
                                                       range=0.3, shape=1.0))

    @property
    def onsets(self):
        return [self.warm + k * self.spacing for k in range(self.n_events)]

    @property
    def windows(self):
        """Start times of the windows: before each command, after the last, and the late hold."""
        starts = [t - self.win for t in self.onsets]
        last = self.onsets[-1] + self.settle
        starts.append(last)
        starts.append(last + self.hold_gap)
        return starts

    @property
    def duration(self):
        return self.windows[-1] + self.win


def sample_sequences(cfg, B, rng):
    cmds, times, scored = [], [], []
    latest = cfg.warm - cfg.win - cfg.settle - 0.05
    for _ in range(B):
        nw = rng.integers(0, cfg.max_warm_cmds + 1)
        wt = sorted(rng.uniform(0.05, latest, nw))
        wt = [t for i, t in enumerate(wt) if i == 0 or t - wt[i - 1] >= 0.15]
        wc = [str(rng.choice(cfg.allowed)) for _ in wt]
        sc = [str(rng.choice(cfg.allowed)) for _ in range(cfg.n_events)]
        cmds.append(wc + sc)
        times.append(list(wt) + cfg.onsets)
        scored.append([COMMANDS[c] for c in sc])
    return make_events(cmds, times), np.array(scored)


def initial_states(circ, B, rng):
    r = circ.topo.roles
    names = circ.topo.names
    v0 = np.zeros((B, circ.topo.n))
    for i, nm in enumerate(names):
        if nm[0] in "AB" and nm[1:].isdigit():
            v0[:, i] = rng.uniform(0.2, 0.9, B)
        elif nm in ("S1", "OUT1", "OUT2"):
            v0[:, i] = rng.uniform(0.0, 0.3, B)
        elif nm == "OFF":
            v0[:, i] = 0.3
    v0[:, r["M1"]] = rng.uniform(0.40, 0.85, B)
    v0[:, r["M2"]] = rng.uniform(0.15, 0.85, B)
    return v0


def build_batch(cfg, circ, B, rng):
    events, scored = sample_sequences(cfg, B, rng)
    U = stream_array(events, cfg.duration, cfg.dt)
    return events, scored, U, initial_states(circ, B, rng)


# ---- features and their gradients ----

def _hann(n):
    w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)
    return w / w.sum()


def brightness(x):
    """x (B, N) -> (B,), and its gradient weights (N,)."""
    w = _hann(x.shape[1])
    return x @ w, w


def top_mean(x, q=0.05, bottom=False):
    """Mean of the top (or bottom) q share of each row; returns value (B,) and gradient (B, N)."""
    B, N = x.shape
    k = max(1, int(round(q * N)))
    order = np.argsort(x, axis=1)
    idx = order[:, :k] if bottom else order[:, -k:]
    g = np.zeros_like(x)
    np.put_along_axis(g, idx, 1.0 / k, axis=1)
    return (g * x).sum(1), g


def log_rate(x, theta, dt, min_cross=2):
    """Log rate from upward crossings of theta. Returns value (B,), ok (B,), gradient (B, N)."""
    B, N = x.shape
    val = np.zeros(B)
    ok = np.zeros(B, bool)
    grad = np.zeros_like(x)
    for r in range(B):
        xr = x[r]
        i = np.where((xr[:-1] < theta) & (xr[1:] >= theta))[0]
        if len(i) < min_cross:
            continue
        d = xr[i + 1] - xr[i]
        tk = (i + (theta - xr[i]) / d) * dt
        k = np.arange(len(i), dtype=float)
        kc = k - k.mean()
        skk = (kc ** 2).sum()
        period = (kc * (tk - tk.mean())).sum() / skk
        if period <= 0:
            continue
        val[r] = -np.log(period)
        ok[r] = True
        dl_dt = -(kc / skk) / period                  # d(log rate)/d(crossing time)
        np.add.at(grad[r], i, dl_dt * dt * (theta - xr[i + 1]) / d ** 2)
        np.add.at(grad[r], i + 1, dl_dt * dt * (xr[i] - theta) / d ** 2)
    return val, ok, grad


def window_features(cfg, L):
    """L (B, T+1, 2): both lines. Returns features per window and their gradient kernels."""
    feats = []
    n = int(round(cfg.win / cfg.dt))
    for t0 in cfg.windows:
        s = int(round(t0 / cfg.dt))
        x1, x2 = L[:, s:s + n, 0], L[:, s:s + n, 1]
        b1, wb = brightness(x1)
        pk1, gpk = top_mean(x1)
        lf2, ok2, glf = log_rate(x2, cfg.theta2, cfg.dt)
        hi2, ghi = top_mean(x2)
        lo2, glo = top_mean(x2, bottom=True)
        dx = np.diff(x2, axis=1)
        tv2 = np.abs(dx).sum(1)                      # total swing: about 2 x amplitude x rate x window
        gtv = np.zeros_like(x2)
        gtv[:, 1:] += np.sign(dx)
        gtv[:, :-1] -= np.sign(dx)
        feats.append(dict(s=s, n=n, b1=b1, wb=wb, pk1=pk1, gpk=gpk, lf2=lf2, ok2=ok2, glf=glf,
                          amp2=hi2 - lo2, gamp=ghi - glo, tv2=tv2, gtv=gtv))
    return feats


def loss_and_grad(cfg, circ, V, scored):
    r = circ.topo.roles
    lines = [r["OUT1"], r["OUT2"]]
    L = V[:, :, lines]
    B = V.shape[0]
    gL = np.zeros_like(L)
    w = cfg.weights
    F = window_features(cfg, L)
    # dLoss/dfeature per window
    g_b1 = [np.zeros(B) for _ in F]
    g_pk = [np.zeros(B) for _ in F]
    g_lf = [np.zeros(B) for _ in F]
    g_amp = [np.zeros(B) for _ in F]
    g_tv = [np.zeros(B) for _ in F]
    total = 0.0
    mb, mf = cfg.b_margin, cfg.f_margin
    stats = dict(d1_n=0, d1_hit=0, d2_n=0, d2_hit=0, ind_n=0, ind_ok=0)

    def hinge_pair(i, j, key, eps, weight, store):
        """Penalise |feature_j - feature_i| beyond half of eps."""
        nonlocal total
        d = F[j][key] - F[i][key]
        ex = np.maximum(0.0, np.abs(d) - 0.5 * eps)
        if key == "lf2":
            m = F[i]["ok2"] & F[j]["ok2"]
            ex = ex * m
        total += weight * ((ex / eps) ** 2).sum()
        gd = weight * 2.0 * ex * np.sign(d) / eps ** 2
        store[j] += gd
        store[i] -= gd
        return np.abs(d) <= eps

    for k in range(cfg.n_events):
        pre, post = k, k + 1
        line = (scored[:, k, 0] > 0).astype(int)
        way = scored[:, k, 1]
        on1, on2 = line == 0, line == 1
        # line 1 commands: brightness moves, peak and line 2's rate stay
        d1 = F[post]["b1"] - F[pre]["b1"]
        v1 = on1 & ~(((way > 0) & (F[pre]["b1"] > cfg.b_hi)) | ((way < 0) & (F[pre]["b1"] < cfg.b_lo)))
        gap = np.maximum(0.0, mb - way * d1) * v1
        over = np.maximum(0.0, way * d1 - cfg.b_cap) * on1
        total += (w["dir"] * gap ** 2 + w["cap"] * over ** 2).sum() / mb ** 2
        gd1 = (-2.0 * w["dir"] * gap * way + 2.0 * w["cap"] * over * way) / mb ** 2
        g_b1[post] += gd1
        g_b1[pre] -= gd1
        stats["d1_n"] += v1.sum()
        stats["d1_hit"] += (v1 & (way * d1 >= mb)).sum()
        # line 2 commands: rate moves, line 1's brightness stays
        ok = F[pre]["ok2"] & F[post]["ok2"]
        d2 = (F[post]["lf2"] - F[pre]["lf2"]) * ok
        v2 = on2 & ok & ~(((way > 0) & (F[pre]["lf2"] > cfg.f_hi)) | ((way < 0) & (F[pre]["lf2"] < cfg.f_lo)))
        gap = np.maximum(0.0, mf - way * d2) * v2
        over = np.maximum(0.0, way * d2 - cfg.f_cap) * on2 * ok
        total += (w["dir"] * gap ** 2 + w["cap"] * over ** 2).sum() / mf ** 2
        gd2 = (-2.0 * w["dir"] * gap * way + 2.0 * w["cap"] * over * way) / mf ** 2
        g_lf[post] += gd2
        g_lf[pre] -= gd2
        stats["d2_n"] += v2.sum()
        stats["d2_hit"] += (v2 & (way * d2 >= mf)).sum()
        # independence: the other line's feature stays within eps; line 1's peak always stays
        d_rate = (F[post]["lf2"] - F[pre]["lf2"]) * ok
        ex = np.maximum(0.0, np.abs(d_rate) - 0.5 * cfg.f_eps) * on1
        total += w["ind"] * ((ex / cfg.f_eps) ** 2).sum()
        gx = w["ind"] * 2.0 * ex * np.sign(d_rate) / cfg.f_eps ** 2
        g_lf[post] += gx
        g_lf[pre] -= gx
        d_b = F[post]["b1"] - F[pre]["b1"]
        ex = np.maximum(0.0, np.abs(d_b) - 0.5 * cfg.b_eps) * on2
        total += w["ind"] * ((ex / cfg.b_eps) ** 2).sum()
        gx = w["ind"] * 2.0 * ex * np.sign(d_b) / cfg.b_eps ** 2
        g_b1[post] += gx
        g_b1[pre] -= gx
        hinge_pair(pre, post, "pk1", cfg.peak_eps, w["peak"], g_pk)
        stats["ind_n"] += B
        stats["ind_ok"] += (np.where(on1, (np.abs(d_rate) <= cfg.f_eps) | ~ok, np.abs(d_b) <= cfg.b_eps)).sum()
    # holding: the last two windows, a hold_gap apart, with no commands
    a, b = len(F) - 2, len(F) - 1
    hb = np.abs(F[b]["b1"] - F[a]["b1"])
    hf = np.abs(F[b]["lf2"] - F[a]["lf2"]) * (F[a]["ok2"] & F[b]["ok2"])
    for key, eps, store in (("b1", cfg.b_eps, g_b1), ("lf2", cfg.f_eps, g_lf), ("pk1", cfg.peak_eps, g_pk)):
        d = F[b][key] - F[a][key]
        if key == "lf2":
            d = d * (F[a]["ok2"] & F[b]["ok2"])
        ex = np.maximum(0.0, np.abs(d) - 0.25 * eps)
        total += w["hold"] * ((ex / eps) ** 2).sum()
        gd = w["hold"] * 2.0 * ex * np.sign(d) / eps ** 2
        store[b] += gd
        store[a] -= gd
    # slow drift: the hold change projected to 10 s; linear, a steady pull rather than a flood
    ws = w.get("slope", 0.0)
    if ws > 0:
        scale = 10.0 / cfg.hold_gap
        for key, eps, store in (("b1", cfg.b_eps, g_b1), ("lf2", cfg.f_eps, g_lf)):
            d = F[b][key] - F[a][key]
            if key == "lf2":
                d = d * (F[a]["ok2"] & F[b]["ok2"])
            sx = np.maximum(0.0, np.abs(d) * scale - 0.5 * eps)
            total += ws * (sx / eps).sum()
            gd = ws * (sx > 0) * np.sign(d) * scale / eps
            store[b] += gd
            store[a] -= gd
    # range and shape, every window
    for i, f in enumerate(F):
        below = np.maximum(0.0, cfg.b_lo - f["b1"])
        above = np.maximum(0.0, f["b1"] - cfg.b_hi)
        total += w["range"] * (below ** 2 + above ** 2).sum() / mb ** 2
        g_b1[i] += w["range"] * (2.0 * above - 2.0 * below) / mb ** 2
        below = np.maximum(0.0, cfg.f_lo - f["lf2"]) * f["ok2"]
        above = np.maximum(0.0, f["lf2"] - cfg.f_hi) * f["ok2"]
        total += w["range"] * (below ** 2 + above ** 2).sum() / mf ** 2
        g_lf[i] += w["range"] * (2.0 * above - 2.0 * below) / mf ** 2
        short = np.maximum(0.0, cfg.peak_min - f["pk1"])
        total += w["shape"] * (short ** 2).sum() / cfg.peak_eps ** 2 * 0.01
        g_pk[i] += -w["shape"] * 2.0 * short / cfg.peak_eps ** 2 * 0.01
        weak = np.maximum(0.0, cfg.amp_min - f["amp2"])
        total += w["shape"] * (weak ** 2).sum() / 0.05 ** 2
        g_amp[i] += -w["shape"] * 2.0 * weak / 0.05 ** 2
        # too slow to measure: push line 2 to swing more often
        tv_min = 2.0 * 0.5 * np.exp(cfg.f_lo) * cfg.win
        slow = np.maximum(0.0, tv_min - f["tv2"]) * ~f["ok2"]
        total += w["shape"] * ((slow / tv_min) ** 2).sum()
        g_tv[i] += -w["shape"] * 2.0 * slow / tv_min ** 2
    # push feature gradients back to the samples
    for i, f in enumerate(F):
        s, n = f["s"], f["n"]
        gL[:, s:s + n, 0] += g_b1[i][:, None] * f["wb"][None, :] + g_pk[i][:, None] * f["gpk"]
        gL[:, s:s + n, 1] += g_lf[i][:, None] * f["glf"] + g_amp[i][:, None] * f["gamp"] + g_tv[i][:, None] * f["gtv"]
    gV = np.zeros_like(V)
    gV[:, :, lines] = gL / B
    scores = dict(loss=total / B,
                  direction=float((stats["d1_hit"] + stats["d2_hit"]) / max(1, stats["d1_n"] + stats["d2_n"])),
                  dir_line1=float(stats["d1_hit"] / max(1, stats["d1_n"])),
                  dir_line2=float(stats["d2_hit"] / max(1, stats["d2_n"])),
                  independence=float(stats["ind_ok"] / max(1, stats["ind_n"])),
                  hold_drift=float(np.median(np.maximum(hb / cfg.b_eps, hf / cfg.f_eps))))
    return total / B, gV, scores
