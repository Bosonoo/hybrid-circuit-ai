"""The four-command task: sequences, loss and scores.

A training sequence has a warm-up with random commands (unscored, so the lines
start at varied levels), then scored commands spaced `spacing` apart, then a
quiet hold. The loss grades only direction, independence, holding and staying
in range, so the circuit chooses how far each command moves a line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tasks.streams import COMMANDS, make_events, stream_array


@dataclass
class TaskConfig:
    dt: float = 0.001
    warm: float = 0.6            # seconds of unscored warm-up
    spacing: float = 0.35        # seconds between scored commands
    n_events: int = 3            # scored commands per sequence
    hold: float = 0.9            # seconds of quiet at the end, scored for holding
    pre: tuple = (-0.03, 0.0)    # level window before a command (relative to onset)
    post: tuple = (0.27, 0.30)   # level window after a command
    R: float = 0.6               # line range used for scoring (normalised volts)
    base: float = 0.0            # levels are measured above this voltage (0.5 puts the band where LEDs conduct)
    margin: float = 0.05         # a command must move its line by >= margin * R
    cap: float = 0.25            # ... and by no more than cap * R
    eps: float = 0.01            # independence and holding tolerance, * R
    lo: float = 0.1              # usable band, as fractions of R
    hi: float = 0.9
    allowed: tuple = ("00", "01", "10", "11")
    max_warm_cmds: int = 3
    push_warmups: float = 0.0    # share of sequences whose warm-up pushes lines toward the edges
    weights: dict = field(default_factory=lambda: dict(dir=1.0, cap=0.3, ind=0.3, hold=0.3, range=0.5))

    @property
    def duration(self):
        return self.warm + self.n_events * self.spacing + self.hold

    @property
    def onsets(self):
        return [self.warm + k * self.spacing for k in range(self.n_events)]

    @property
    def hold_start(self):
        return self.onsets[-1] + self.post[1]


def sample_sequences(cfg, B, rng):
    """Random command sequences. Returns (events, scored) where scored is (B, K, 2) of (line, way)."""
    cmds, times, scored = [], [], []
    for _ in range(B):
        if rng.random() >= cfg.push_warmups:
            # random warm-up commands
            nw = rng.integers(0, cfg.max_warm_cmds + 1)
            wt = sorted(rng.uniform(0.05, cfg.warm - 0.15, nw))
            wt = [t for i, t in enumerate(wt) if i == 0 or t - wt[i - 1] >= 0.15]
            wc = [str(rng.choice(cfg.allowed)) for _ in wt]
        else:
            # repeated pushes, so training also starts from levels near the edges
            pushes = [str(rng.choice(cfg.allowed)) for _ in range(2)]
            wt = list(0.05 + 0.1 * np.arange(5))
            wc = [pushes[i % 2] for i in range(5)]
        sc = [str(rng.choice(cfg.allowed)) for _ in range(cfg.n_events)]
        cmds.append(wc + sc)
        times.append(list(wt) + cfg.onsets)
        scored.append([COMMANDS[c] for c in sc])
    return make_events(cmds, times), np.array(scored)


def initial_states(circ, B, rng, cfg=None):
    """Varied starting charge on the hidden nodes, so lines start at varied levels."""
    v0 = np.full((B, circ.topo.n), 0.3)
    v0 += rng.normal(0.0, 0.15, v0.shape)
    v0[:, circ.topo.roles["W"]] = 0.0
    v0[:, circ.topo.roles["D"]] = 0.0
    if cfg is not None and cfg.base > 0:
        for line in ("OUT1", "OUT2"):
            v0[:, circ.topo.roles[line]] = cfg.base + cfg.R * rng.uniform(0.2, 0.8, B)
    return v0


def _idx(cfg, t):
    return int(round(t / cfg.dt))


def event_windows(cfg):
    """Step indices of the pre and post windows for each scored command."""
    pre, post = [], []
    for t in cfg.onsets:
        pre.append(np.arange(_idx(cfg, t + cfg.pre[0]), _idx(cfg, t + cfg.pre[1]) + 1))
        post.append(np.arange(_idx(cfg, t + cfg.post[0]), _idx(cfg, t + cfg.post[1]) + 1))
    return pre, post


def loss_and_grad(cfg, circ, V, scored):
    """Loss on line levels, its gradient w.r.t. the states V (B, T+1, n), and scores."""
    r = circ.topo.roles
    lines = [r["OUT1"], r["OUT2"]]
    L = V[:, :, lines] - cfg.base           # (B, T+1, 2)
    gL = np.zeros_like(L)
    B = V.shape[0]
    R, m, capv, eps = cfg.R, cfg.margin * cfg.R, cfg.cap * cfg.R, cfg.eps * cfg.R
    lo, hi = cfg.lo * R, cfg.hi * R
    w = cfg.weights
    pre_w, post_w = event_windows(cfg)
    total = 0.0
    n_dir = hits = ind_bad = n_ind = 0
    for k in range(cfg.n_events):
        line = (scored[:, k, 0] > 0).astype(int)      # 0 -> line 1, 1 -> line 2
        way = scored[:, k, 1]
        bi = np.arange(B)
        pre = L[:, pre_w[k], :].mean(1)                # (B, 2)
        post = L[:, post_w[k], :].mean(1)
        delta = post - pre
        dsel = delta[bi, line]
        doth = delta[bi, 1 - line]
        presel = pre[bi, line]
        valid = ~(((way > 0) & (presel > hi)) | ((way < 0) & (presel < lo)))
        # direction: hinge
        gap = np.maximum(0.0, m - way * dsel) * valid
        total += w["dir"] * (gap ** 2).sum() / m ** 2
        g_dsel = w["dir"] * (-2.0 * gap * way) / m ** 2
        # step cap
        over = np.maximum(0.0, way * dsel - capv)
        total += w["cap"] * (over ** 2).sum() / m ** 2
        g_dsel += w["cap"] * (2.0 * over * way) / m ** 2
        # independence: penalise only the part of the other line's change beyond half the tolerance
        ex = np.maximum(0.0, np.abs(doth) - 0.5 * eps)
        total += w["ind"] * ((ex / eps) ** 2).sum()
        g_doth = w["ind"] * 2.0 * ex * np.sign(doth) / eps ** 2
        # push gradients back through the window means
        g_delta = np.zeros((B, 2))
        g_delta[bi, line] = g_dsel
        g_delta[bi, 1 - line] = g_doth
        gL[:, post_w[k], :] += g_delta[:, None, :] / len(post_w[k])
        gL[:, pre_w[k], :] -= g_delta[:, None, :] / len(pre_w[k])
        # scores
        n_dir += valid.sum()
        hits += (valid & (way * dsel >= m)).sum()
        n_ind += B
        ind_bad += (np.abs(doth) > eps).sum()
    # holding: stay at the level reached at the start of the quiet period
    h0 = _idx(cfg, cfg.hold_start)
    hold = L[:, h0:, :] - L[:, h0:h0 + 1, :]
    nh = hold.shape[1]
    hx = np.maximum(0.0, np.abs(hold) - 0.25 * eps)
    total += w["hold"] * ((hx / eps) ** 2).sum() / nh
    gh = w["hold"] * 2.0 * hx * np.sign(hold) / eps ** 2 / nh
    gL[:, h0:, :] += gh
    gL[:, h0, :] -= gh.sum(1)
    drift = np.abs(hold).max(1).max(1) / R
    # slow drift: the slope over the settled part of the hold, projected to 10 s
    s0h = h0 + _idx(cfg, 0.3)
    span = (L.shape[1] - 1 - s0h) * cfg.dt
    slope10 = (L[:, -1, :] - L[:, s0h, :]) * (10.0 / span)
    sx = np.maximum(0.0, np.abs(slope10) - 0.5 * eps)
    ws = w.get("slope", 0.0)
    total += ws * (sx / eps).sum()                       # linear: a steady pull, never a flood
    gs = ws * (sx > 0) * np.sign(slope10) / eps * (10.0 / span)
    gL[:, -1, :] += gs
    gL[:, s0h, :] -= gs
    # range: stay inside the usable band once scoring starts
    s0 = _idx(cfg, cfg.warm)
    seg = L[:, s0:, :]
    below = np.maximum(0.0, lo - seg)
    above = np.maximum(0.0, seg - hi)
    ns = seg.shape[1]
    total += w["range"] * ((below ** 2 + above ** 2).sum()) / m ** 2 / ns
    gL[:, s0:, :] += w["range"] * (2.0 * above - 2.0 * below) / m ** 2 / ns
    gV = np.zeros_like(V)
    gV[:, :, lines] = gL / B
    scores = dict(loss=total / B,
                  direction=hits / max(1, n_dir),
                  independence=1.0 - ind_bad / max(1, n_ind),
                  hold_drift=float(np.median(drift)))
    return total / B, gV, scores


def build_batch(cfg, circ, B, rng):
    events, scored = sample_sequences(cfg, B, rng)
    U = stream_array(events, cfg.duration, cfg.dt)        # (B, T, 2) at step starts
    v0 = initial_states(circ, B, rng, cfg)
    return events, scored, U, v0
