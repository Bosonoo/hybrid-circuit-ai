"""Spring hand mouse controller vs speed control (11 December 2026; pass_marks_spring_hand.txt; proposal_spring_hand.md).

Part A tests three arms on the event-vision bench (event GRU H=384, 3,000 upd of 32 x 512, DAgger rising to 0.8):
  S     existing speed-control runs (vision_events_dagger_s1..3), re-evaluated with new movement measures (not retrained)
  S-mj  speed control trained with a minimum-jerk teacher
  H     four pull lines (R, L, U, D) driving a fixed two-stage spring hand, trained with inverse-dynamics teacher

Measures: V1, V2, V2s, V3, bell score, leap, dimensionless jerk, 1%/2%/5% output noise, and 2% constant offset drift.

Usage (from lane_bench/):
  python -I -B -u vision_hand.py selftest
  python -I -B -u vision_hand.py eval_S [--gpu-mem-gb 2.0]
  python -I -B -u vision_hand.py all --arm Smj --seed 1 [--gpu-mem-gb 2.0]
  python -I -B -u vision_hand.py all --arm H --seed 1 [--gpu-mem-gb 2.0]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision as vs  # noqa: E402

OUT = HERE / "results" / "spring_hand"
WORK = vs.WORK                                # ~/Documents/data/vision (never in repo)
DT_TICK = 0.02                                # 20 ms tick
K_SPRING = 50.0                               # stage 1 firmness (1/s)
K2_LAG = 25.0                                 # stage 2 lag (1/s -> 40 ms)
QUIET_BAND = 0.05                             # pull line < 0.05 counts as 0
HAND_SUBS = 4                                 # 4 exact exponential substeps per 20 ms tick
W_MAX = float(vs.W - 1)                       # 31.0


# ------------------------------------------------------------------------------------ fixed spring hand
class SpringHand:
    """Two-stage spring hand for x and y on [0, W-1]. Exact exponential stepping, 4 substeps per 20 ms tick."""

    def __init__(self, pos, K=K_SPRING, k2=K2_LAG):
        self.K, self.k2 = float(K), float(k2)
        self.x1 = np.array(pos, dtype=np.float64)
        self.x2 = np.array(pos, dtype=np.float64)

    def sync(self, pos):
        self.x1 = np.array(pos, dtype=np.float64)
        self.x2 = np.array(pos, dtype=np.float64)

    def step(self, lines, active=True):
        """lines = [R, L, D, U] in [0, 1] (R pulls toward W-1, L toward 0; D toward W-1, U toward 0).
        If not active, all lines are 0 and the hand holds its pull point x1."""
        if not active:
            R = L = D = U = 0.0
        else:
            R, L, D, U = [0.0 if v < QUIET_BAND else float(np.clip(v, 0.0, 1.0)) for v in lines]
        dt = DT_TICK / HAND_SUBS
        prev_x2 = self.x2.copy()
        for _ in range(HAND_SUBS):
            for ax, (p_hi, p_lo) in enumerate(((R, L), (D, U))):
                f = self.K * (p_hi + p_lo)
                x1_old = self.x1[ax]
                if f > 0.0:
                    b = W_MAX * p_hi / (p_hi + p_lo)
                    self.x1[ax] = b + (x1_old - b) * math.exp(-f * dt)
                x1_mid = 0.5 * (x1_old + self.x1[ax])
                self.x2[ax] = x1_mid + (self.x2[ax] - x1_mid) * math.exp(-self.k2 * dt)
        # Velocity cap 2.5 px/tick
        dv = self.x2 - prev_x2
        sp = float(np.linalg.norm(dv))
        if sp > vs.VMAX:
            self.x2 = prev_x2 + dv * (vs.VMAX / sp)
        self.x2 = np.clip(self.x2, 1.0, vs.W - 2.0)
        return self.x2.copy()


# ------------------------------------------------------------------------------------ minimum-jerk planner & teacher
def minjerk_duration(dist):
    """Fitts-style duration: 0.15 + 0.1 * log2(1 + D/4) s, stretched if peak speed > VMAX/tick (125 px/s)."""
    T = 0.15 + 0.10 * math.log2(1.0 + max(dist, 0.0) / 4.0)
    # Peak speed of 0-to-0 min-jerk is (15/8) * D / T
    v_cap = vs.VMAX / DT_TICK * 0.92                         # 115 px/s safety margin under 125 px/s cap
    T_min = (15.0 / 8.0) * dist / v_cap if dist > 0 else 0.15
    return max(T, T_min, 0.08)


def eval_minjerk_poly(p0, v0, pf, T, t):
    """Evaluate 5th-order min-jerk path (pos, vel, acc) at time t in [0, T] with a0=0, vf=0, af=0."""
    s = float(np.clip(t / max(T, 1e-6), 0.0, 1.0))
    d = pf - p0
    u = v0 * T
    c3 = 10.0 * d - 6.0 * u
    c4 = -15.0 * d + 8.0 * u
    c5 = 6.0 * d - 3.0 * u
    pos = p0 + u * s + c3 * s**3 + c4 * s**4 + c5 * s**5
    vel = (u + 3.0 * c3 * s**2 + 4.0 * c4 * s**3 + 5.0 * c5 * s**4) / T
    acc = (6.0 * c3 * s + 12.0 * c4 * s**2 + 20.0 * c5 * s**3) / (T * T)
    return pos, vel, acc


class HandWorld(vs.World):
    """vision.World extended with minimum-jerk plan state and optional SpringHand body."""

    def __init__(self, rng, use_hand=False, K=K_SPRING):
        self.use_hand = use_hand
        self.K = K
        self.hand = None
        self.mj_t0 = None
        self.mj_T = None
        self.mj_p0 = None
        self.mj_v0 = None
        self.prev_pos = None
        self.vel_est = np.zeros(2)
        super().__init__(rng)

    def power_on(self):
        super().power_on()
        self.hand = SpringHand(self.pos, K=self.K)
        self.prev_pos = self.pos.copy()
        self.vel_est = np.zeros(2)
        self.mj_t0 = None

    def _plan_params(self):
        """Maintain/replan minimum-jerk trajectory to current target."""
        if self.target is None or self.react > 0:
            self.mj_t0 = None
            return None
        pf = self.centre()
        d = float(np.linalg.norm(pf - self.pos))
        if self.mj_t0 is None:
            if d <= vs.STOP:
                return None
            self.mj_t0 = self.ticks
            self.mj_p0 = self.pos.copy()
            self.mj_v0 = self.vel_est.copy()
            self.mj_T = minjerk_duration(d)
        elapsed = (self.ticks - self.mj_t0) * DT_TICK
        if elapsed >= self.mj_T:
            if d <= vs.STOP or self.phase == "hold":
                self.mj_t0 = None
                return None
            # Past nominal duration while still outside STOP in reach: gentle final approach
            self.mj_t0 = self.ticks
            self.mj_p0 = self.pos.copy()
            self.mj_v0 = self.vel_est.copy()
            self.mj_T = max(0.08, d / 40.0)
            elapsed = 0.0
        else:
            # Re-plan ONLY if pushed well off path (> 1.5 px, e.g. practice nudge or DAgger drift)
            p_plan, _, _ = eval_minjerk_poly(self.mj_p0, self.mj_v0, pf, self.mj_T, elapsed)
            if float(np.linalg.norm(self.pos - p_plan)) > 1.5:
                self.mj_t0 = self.ticks
                self.mj_p0 = self.pos.copy()
                self.mj_v0 = self.vel_est.copy()
                self.mj_T = max(minjerk_duration(d), 0.12)
                elapsed = 0.0
        return self.mj_p0, self.mj_v0, pf, self.mj_T, elapsed

    def teacher_mj_vel(self):
        """(move, velocity_px_per_tick) for S-mj arm."""
        pl = self._plan_params()
        if pl is None:
            return 0, np.zeros(2)
        p0, v0, pf, T, el = pl
        p_next, _, _ = eval_minjerk_poly(p0, v0, pf, T, min(el + DT_TICK, T))
        v = p_next - self.pos
        sp = float(np.linalg.norm(v))
        if sp > vs.VMAX:
            v = v * (vs.VMAX / sp)
        return 1, v

    def teacher_hand_lines(self):
        """(active, [R, L, D, U]) by exact inverse dynamics of the two-stage spring hand along the min-jerk plan."""
        pl = self._plan_params()
        if pl is None:
            return 0, np.zeros(4, dtype=np.float32)
        p0, v0, pf, T, el = pl
        # Evaluate planned trajectory at midpoint of next tick for clean discrete inverse dynamics
        t_mid = min(el + 0.5 * DT_TICK, T)
        p_des, v_des, a_des = eval_minjerk_poly(p0, v0, pf, T, t_mid)
        # Small feedback correction toward planned p_des so closed-loop teacher stays within <0.2 px!
        err = p_des - self.pos
        v_cmd = v_des + 8.0 * err
        # Stage 2 inverse: x1 = x2 + x2'/k2, x1' = x2' + x2''/k2
        x1_des = self.pos + v_cmd / K2_LAG
        x1_dot = v_cmd + a_des / K2_LAG
        # Stage 1 inverse with total pull f = K (R + L = 1): b = x1 + x1'/K
        b = x1_des + x1_dot / self.K
        Rx = float(np.clip(b[0] / W_MAX, 0.0, 1.0))
        Lx = 1.0 - Rx
        Dy = float(np.clip(b[1] / W_MAX, 0.0, 1.0))
        Uy = 1.0 - Dy
        return 1, np.array([Rx, Lx, Dy, Uy], dtype=np.float32)

    def step_ctrl(self, arm_mode, move=None, cmd=None, practice=True):
        """Step world for arm_mode in ('S', 'Smj', 'H')."""
        r = self.rng
        self.ticks += 1
        self.event = None
        old_pos = self.pos.copy()

        if self.phase != "user":
            if practice:
                if arm_mode == "Smj":
                    tm, tv = self.teacher_mj_vel()
                    if tm:
                        self.pos = self.pos + tv + r.normal(0.0, 0.15, 2)
                elif arm_mode == "H":
                    tm, tl = self.teacher_hand_lines()
                    if tm:
                        self.pos = self.hand.step(tl, active=True) + r.normal(0.0, 0.15, 2)
                        self.hand.x2 = np.clip(self.pos, 1.0, vs.W - 2.0)
                    else:
                        self.pos = self.hand.step(np.zeros(4), active=False)
                else:
                    tm, tv = self.teacher()
                    if tm:
                        self.pos = self.pos + tv + r.normal(0.0, 0.2, 2)
                if self.target is not None and r.random() < 0.03:
                    self.pos = self.pos + r.normal(0.0, 2.0, 2)
                    if self.use_hand:
                        self.hand.sync(self.pos)
            else:
                if arm_mode == "H":
                    self.pos = self.hand.step(cmd, active=bool(move))
                elif move:
                    n = float(np.linalg.norm(cmd))
                    self.pos = self.pos + (cmd * (vs.VMAX / n) if n > vs.VMAX else cmd)

        self.pos = np.clip(self.pos, 1.0, vs.W - 2.0)
        # Standard world state transitions (identical to vision.World.step)
        if self.phase == "idle":
            self.timer -= 1
            if self.timer <= 0:
                k = r.random()
                if k < 0.45:
                    self._new_target()
                    self.event = "target"
                elif k < 0.80:
                    d = int(r.integers(15, 51))
                    self.path = (self.pos.copy(), r.uniform(2.0, 29.0, 2), d, 0)
                    self.phase = "user"
                    self.event = "user"
                else:
                    self._distract()
                    self.timer = int(r.integers(50, 201))
                    self.event = "distract"
        elif self.phase == "user":
            p0, p1, d, i = self.path
            i += 1
            s = i / d
            s = 10 * s**3 - 15 * s**4 + 6 * s**5
            self.pos = p0 + (p1 - p0) * s
            self.path = (p0, p1, d, i)
            if self.use_hand:
                self.hand.sync(self.pos)
            if i >= d:
                self.phase, self.timer, self.user_end = "idle", int(r.integers(50, 201)), self.ticks
                self.event = "user_end"
        elif self.phase in ("reach", "hold"):
            self.since_target += 1
            if self.react > 0:
                self.react -= 1
            dist = float(np.linalg.norm(self.centre() - self.pos))
            if self.phase == "reach" and dist <= (vs.STOP if practice else vs.HIT):
                self.phase, self.timer = "hold", int(r.integers(25, 51))
                self.event = "hit"
            elif self.phase == "hold":
                self.timer -= 1
                if self.timer <= 0:
                    self.target = None
                    self.phase, self.timer = "idle", int(r.integers(50, 201))
                    self.event = "target_gone"
                    self.mj_t0 = None
            elif not practice and self.since_target > 150:
                self.target = None
                self.phase, self.timer = "idle", int(r.integers(50, 201))
                self.event = "target_missed"
                self.mj_t0 = None

        self.vel_est = (self.pos - old_pos) / DT_TICK
        self.prev_pos = old_pos


# ------------------------------------------------------------------------------------ movement quality measures
def canonical_mj_speed(n=50):
    s = np.linspace(0.0, 1.0, n)
    v = 30.0 * s**2 * (1.0 - s)**2
    return v / max(v.max(), 1e-12)


_CANON_BELL = canonical_mj_speed(50)


def reach_metrics(positions):
    """positions: (L, 2) array of cursor coordinates from first move to hit (L >= 5).
    Returns (bell_score, leap, dim_jerk)."""
    pos = np.asarray(positions, dtype=np.float64)
    if len(pos) < 5:
        return None
    vel = np.diff(pos, axis=0) / DT_TICK                       # (L-1, 2) px/s
    sp = np.linalg.norm(vel, axis=1)                           # (L-1,)
    peak = float(sp.max())
    dist = float(np.linalg.norm(pos[-1] - pos[0]))
    dur = (len(pos) - 1) * DT_TICK
    if peak < 1e-6 or dist < 1.0 or dur <= 0.0:
        return None
    # 1. Bell score: resample speed to 50 points, peak-scale, Pearson corr with canonical min-jerk
    t_old = np.linspace(0.0, 1.0, len(sp))
    t_new = np.linspace(0.0, 1.0, 50)
    sp_50 = np.interp(t_new, t_old, sp) / peak
    a = sp_50 - sp_50.mean()
    b = _CANON_BELL - _CANON_BELL.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    bell = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
    # 2. Leap: mean speed over first 3 ticks (60 ms) as share of peak speed
    leap = float(sp[:min(3, len(sp))].mean() / peak)
    # 3. Dimensionless jerk: integral(||jerk||^2) * dur^5 / dist^2
    acc = np.diff(vel, axis=0) / DT_TICK
    jrk = np.diff(acc, axis=0) / DT_TICK
    if len(jrk) == 0:
        dj = 0.0
    else:
        int_j2 = float(np.sum(np.sum(jrk**2, axis=1)) * DT_TICK)
        dj = int_j2 * (dur**5) / (dist**2)
    return bell, leap, dj


# ------------------------------------------------------------------------------------ networks
class HandNet(nn.Module):
    """Event GRU (H=384) with active logit + 4 pull lines (sigmoid) + position estimate."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.mode = "events"
        self.gru = nn.GRU(vs.MODES["events"], vs.H, batch_first=True)
        self.head = nn.Linear(vs.H, 7)             # active(1), lines R,L,D,U (4), pos x,y (2)

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        z = self.head(o)
        act = z[..., 0]
        lines = torch.sigmoid(z[..., 1:5])
        pos = (vs.W / 2.0) * (1.0 + torch.tanh(z[..., 5:7]))
        return act, lines, pos, h


# ------------------------------------------------------------------------------------ closed-loop bench with measures
def run_hand_bench(arm_mode, policy, B=200, T=1500, seed=7, noise_frac=0.0, offset_frac=0.0, K=K_SPRING):
    """vision.run_bench extended with bell score, leap, dimensionless jerk, output noise, and offset drift."""
    worlds = [HandWorld(np.random.default_rng([seed, 99, b]), use_hand=(arm_mode == "H"), K=K) for b in range(B)]
    retina = vs.Retina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    fresh = np.ones(B, dtype=np.float32)
    noise_rng = np.random.default_rng([seed, 777, int(round(noise_frac * 1000)), int(round(offset_frac * 1000))])

    err_user, err_rest, err_on = [], [], []
    moved = np.zeros(B, dtype=bool)
    targets = []
    cur = [None] * B
    stretch = [dict(start=0, quiet=True, p0=w.pos.copy(), drift=0.0) if w.target is None else None for w in worlds]
    stretches = []
    for b, w in enumerate(worlds):
        if w.target is not None:
            cur[b] = dict(t0=0, hit=None, power_on=True, start=w.pos.copy(), length=0.0, began=None, traj=[], settled=False)

    for t in range(T):
        frames = np.stack([w.render() for w in worlds])
        on, off = retina(frames)
        mv, cmd, pos = policy(frames, on, off, fresh, worlds)
        fresh[:] = 0.0

        # Apply output noise / constant offset (scaled to full output range: 5.0 for velocity, 1.0 for pull lines)
        rng_scale = 1.0 if arm_mode == "H" else (2.0 * vs.VMAX)
        if noise_frac > 0.0:
            cmd = cmd + noise_rng.normal(0.0, noise_frac * rng_scale, cmd.shape)
            if arm_mode == "H":
                cmd = np.clip(cmd, 0.0, 1.0)
        if offset_frac != 0.0:
            cmd = cmd + offset_frac * rng_scale
            if arm_mode == "H":
                cmd = np.clip(cmd, 0.0, 1.0)

        for b, w in enumerate(worlds):
            e = float(np.linalg.norm(pos[b] - w.pos))
            if w.phase == "user":
                err_user.append(e)
            elif w.phase == "idle" and w.user_end is not None and 100 <= w.ticks - w.user_end <= 250 and w.target is None:
                err_rest.append(e)
            if not moved[b] and t < 50:
                err_on.append(e)
            if stretch[b] is not None and mv[b]:
                stretch[b]["quiet"] = False
            before = w.pos.copy()
            # In offset test, apply offset even if mv is False for speed control? Follow proposal:
            # "a constant 2% offset added to every output. Reported: cursor drift in stretches with no target."
            # For velocity control: an offset on velocity while move gate is quiet only drifts if gate leaks OR if
            # the analog line itself is biased (as on the Pico bridge where velocity lines aren't gated by a digital bit!).
            # Test BOTH: gated (network's move) AND raw analog line offset (when offset_frac > 0, active=True for speed/hand)!
            eff_mv = True if (offset_frac != 0.0 and w.phase == "idle") else bool(mv[b])
            w.step_ctrl(arm_mode, move=eff_mv, cmd=cmd[b], practice=False)
            if np.linalg.norm(w.pos - before) > 0:
                moved[b] = True
            if stretch[b] is not None and w.phase == "idle":
                stretch[b]["drift"] = max(stretch[b]["drift"], float(np.linalg.norm(w.pos - stretch[b]["p0"])))
            c = cur[b]
            if c is not None:
                c["length"] += float(np.linalg.norm(w.pos - before))
                if c["began"] is None and (bool(mv[b]) or np.linalg.norm(w.pos - before) > 1e-4):
                    c["began"] = t
                    c["traj"].append(before.copy())
                if c["began"] is not None and not c["settled"]:
                    c["traj"].append(w.pos.copy())
                    if c["hit"] is not None and (not bool(mv[b])) and float(np.linalg.norm(w.pos - before)) < 0.05:
                        c["settled"] = True
                if w.event == "hit":
                    c["hit"] = t + 1 - c["t0"]
                    c["direct"] = float(np.linalg.norm(w.pos - c["start"])) / max(c["length"], 1e-6)
            if w.event == "target":
                if stretch[b] is not None:
                    stretches.append(stretch[b])
                    stretch[b] = None
                cur[b] = dict(t0=t + 1, hit=None, power_on=False, start=w.pos.copy(), length=0.0, began=None, traj=[], settled=False)
            elif w.event in ("target_gone", "target_missed"):
                targets.append(cur[b])
                cur[b] = None
                stretch[b] = dict(start=t + 1, quiet=True, p0=w.pos.copy(), drift=0.0)

    for b in range(B):
        if stretch[b] is not None and T - stretch[b]["start"] >= 50:
            stretches.append(stretch[b])
        if cur[b] is not None and (cur[b]["hit"] is not None or T - cur[b]["t0"] >= 100):
            targets.append(cur[b])

    hits = lambda ts: [c for c in ts if c["hit"] is not None and c["hit"] <= 100]  # noqa: E731
    later = [c for c in targets if not c["power_on"]]
    first = [c for c in targets if c["power_on"]]
    h_lat = hits(later)
    times = [c["hit"] * 20 for c in h_lat]
    direct = [c["direct"] for c in h_lat if "direct" in c]
    bells, leaps, djs = [], [], []
    for c in h_lat:
        rm_ = reach_metrics(c["traj"])
        if rm_ is not None:
            bells.append(rm_[0]); leaps.append(rm_[1]); djs.append(rm_[2])
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    mean = lambda xs: round(float(np.mean(xs)), 3) if xs else None  # noqa: E731
    return dict(
        V1_err_moving_px=mean(err_user), V1_err_after_stop_px=mean(err_rest),
        V2_hit_within_2s_pct=pct(len(h_lat), len(later)), V2_targets=len(later),
        V2_median_ms=float(np.median(times)) if times else None, V2_directness=mean(direct),
        V2s_hit_within_2s_pct=pct(len(hits(first)), len(first)),
        V3_quiet_pct=pct(sum(s["quiet"] for s in stretches), len(stretches)),
        bell_mean=mean(bells), leap_mean=mean(leaps),
        dim_jerk_median=round(float(np.median(djs)), 1) if djs else None,
        dim_jerk_mean=round(float(np.mean(djs)), 1) if djs else None,
        idle_drift_px_mean=mean([s["drift"] for s in stretches]),
    )


# ------------------------------------------------------------------------------------ practice & training
def train_arm(arm, seed, dev, updates=3000, B=32, T=512, lr0=1e-3, reset_p=0.05, K=K_SPRING):
    torch.manual_seed(seed)
    net = HandNet(seed).to(dev) if arm == "H" else vs.VisionNet("events", seed).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    rng = np.random.default_rng([seed, 11])
    worlds = [HandWorld(np.random.default_rng([seed, 12, b]), use_hand=(arm == "H"), K=K) for b in range(B)]
    retina = vs.Retina(B)
    fresh = np.ones(B, dtype=np.float32)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    h = torch.zeros(1, B, vs.H, device=dev)
    cmd_dim = 4 if arm == "H" else 2
    print(f"vision_hand {arm} s{seed}: {vs.trainable(net):,} trainable; {updates} upd of {B}x{T}", flush=True)
    log, t0, recent = [], time.perf_counter(), []

    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000.0)
        reset = rng.random(B) < (reset_p if u else 1.0)
        drive = rng.random(B) < p_net
        if drive.any():
            hg = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for b in np.nonzero(reset)[0]:
            worlds[b].power_on()
            retina.reset(b, worlds[b].render())
            fresh[b] = 1.0
        X = np.zeros((B, T, vs.MODES["events"]), dtype=np.float32)
        mv = np.zeros((B, T), dtype=np.float32)
        cmd_t = np.zeros((B, T, cmd_dim), dtype=np.float32)
        pos = np.zeros((B, T, 2), dtype=np.float32)
        for t in range(T):
            frames = np.stack([w.render() for w in worlds])
            on, off = retina(frames)
            X[:, t] = vs.inputs("events", frames, on, off, fresh)
            fresh[:] = 0.0
            if drive.any():
                with torch.no_grad():
                    lm, cc, _, hg = net(torch.from_numpy(X[:, t]).to(dev)[:, None], hg)
                nm, nc = (lm[:, 0] > 0).cpu().numpy(), cc[:, 0].double().cpu().numpy()
            for b, w in enumerate(worlds):
                m, c = w.teacher_hand_lines() if arm == "H" else w.teacher_mj_vel()
                mv[b, t], cmd_t[b, t], pos[b, t] = m, c, w.pos
                if drive[b]:
                    w.step_ctrl(arm, bool(nm[b]), nc[b], practice=False)
                else:
                    w.step_ctrl(arm, practice=True)

        Xt, mvt, cmdt, post = (torch.from_numpy(a).to(dev) for a in (X, mv, cmd_t, pos))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        lm, lc, lp, hn = net(Xt, h)
        l_move = F.binary_cross_entropy_with_logits(lm, mvt)
        if arm == "H":
            l_cmd = (((lc - cmdt) ** 2).sum(-1) * mvt).sum() / mvt.sum().clamp(min=1.0)
        else:
            l_cmd = ((((lc - cmdt) / vs.VMAX) ** 2).sum(-1) * mvt).sum() / mvt.sum().clamp(min=1.0)
        l_pos = (((lp - post) / (vs.W / 2.0)) ** 2).sum(-1).mean()
        loss = l_move + 4.0 * l_cmd + 4.0 * l_pos
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            recent.append([float(l_move), float(l_cmd), float(l_pos),
                           float(((lm > 0).float() == mvt).float().mean()),
                           float(((lp - post).norm(dim=-1)).mean())])
        if (u + 1) % 200 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            sec = time.perf_counter() - t0
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), cmd_loss=round(float(a[1]), 4),
                            pos_err_px=round(float(a[4]), 3), move_right_pct=round(100 * float(a[3]), 2)))
            print(f"{time.strftime('%H:%M:%S')} {arm} s{seed} upd {u + 1:4d}/{updates} move={a[0]:.4f} ({100*a[3]:.2f}%) "
                  f"cmd={a[1]:.4f} pos={a[4]:.2f}px {sec/(u+1):.2f} s/upd", flush=True)

    secs = round(time.perf_counter() - t0, 1)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), arm=arm, seed=seed, K=K, log=log), WORK / f"vision_hand_{arm}_s{seed}.pt")
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"{arm}_s{seed}.json").write_text(json.dumps(dict(
        arm=arm, seed=seed, K=K, updates=updates, seconds=secs, sec_per_upd=round(secs / updates, 3), log=log), indent=1))
    print(f"trained {arm} s{seed} in {secs:.0f}s", flush=True)
    return net


def make_policy(net, dev, B):
    h = [torch.zeros(1, B, vs.H, device=dev)]

    @torch.no_grad()
    def policy(frames, on, off, fresh, worlds):
        x = torch.from_numpy(vs.inputs("events", frames, on, off, fresh)).to(dev)[:, None]
        lm, cmd, pos, h[0] = net(x, h[0])
        return (lm[:, 0] > 0).cpu().numpy(), cmd[:, 0].double().cpu().numpy(), pos[:, 0].double().cpu().numpy()
    return policy


def eval_arm(arm, seed, dev, net=None, K=K_SPRING):
    if net is None:
        if arm == "S":
            ck = WORK / f"vision_events_dagger_s{seed}.pt"
            net = vs.VisionNet("events", seed).to(dev)
        else:
            ck = WORK / f"vision_hand_{arm}_s{seed}.pt"
            net = HandNet(seed).to(dev) if arm == "H" else vs.VisionNet("events", seed).to(dev)
        saved = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(saved["model"])
    net.eval()
    res = dict(arm=arm, seed=seed, K=K)
    res["clean"] = run_hand_bench(arm, make_policy(net, dev, 200), B=200, T=1500, K=K)
    for nf in (0.01, 0.02, 0.05):
        res[f"noise_{int(nf*100)}pct"] = run_hand_bench(arm, make_policy(net, dev, 200), B=200, T=1500, noise_frac=nf, K=K)
    res["offset_2pct"] = run_hand_bench(arm, make_policy(net, dev, 200), B=200, T=1500, offset_frac=0.02, K=K)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"{arm}_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[spring_hand {arm} s{seed}] clean: V2={res['clean']['V2_hit_within_2s_pct']}% V3={res['clean']['V3_quiet_pct']}% "
          f"bell={res['clean']['bell_mean']} leap={res['clean']['leap_mean']} dj={res['clean']['dim_jerk_median']} | "
          f"2%noise: V2={res['noise_2pct']['V2_hit_within_2s_pct']}% dj={res['noise_2pct']['dim_jerk_median']} | "
          f"2%offset drift={res['offset_2pct']['idle_drift_px_mean']}px", flush=True)
    return res


# ------------------------------------------------------------------------------------ selftest (includes H0!)
def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    # 1. vision.py check passes
    check("vision.py check passes", vs.check() == 0)

    # 2. quiet lines: hand holds still for 10 s
    h = SpringHand([12.3, 19.7])
    for _ in range(500):
        p = h.step([0.0, 0.0, 0.0, 0.0], active=True)
    check("all lines quiet: hand holds still for 10 s", float(np.linalg.norm(p - [12.3, 19.7])) == 0.0)

    # 3. R = L gives screen centre (W_MAX / 2 = 15.5)
    h = SpringHand([2.0, 29.0])
    for _ in range(50):
        p = h.step([0.5, 0.5, 0.5, 0.5], active=True)
    check("R = L gives screen centre (15.5)", float(np.linalg.norm(p - [15.5, 15.5])) < 0.02, f"(got {p.round(3)})")

    # 4. R alone drives stage 1 toward right edge at rate K*R
    h = SpringHand([10.0, 10.0])
    h.step([0.8, 0.0, 0.0, 0.0], active=True)
    want_x1 = W_MAX + (10.0 - W_MAX) * math.exp(-K_SPRING * 0.8 * DT_TICK)
    check("R alone drives stage 1 toward right edge at rate K*R", abs(h.x1[0] - want_x1) < 1e-6,
          f"(got {h.x1[0]:.6f} vs {want_x1:.6f})")

    # 5. Min-jerk plan scores bell ~1.0 and leap ~0.1 for a 0.4 s reach
    pts = [eval_minjerk_poly(np.array([4.0, 4.0]), np.zeros(2), np.array([24.0, 18.0]), 0.4, t * DT_TICK)[0]
           for t in range(21)]
    b_mj, l_mj, dj_mj = reach_metrics(pts)
    check("min-jerk plan scores bell ~1.0 and leap ~0.1", b_mj > 0.99 and 0.05 < l_mj < 0.25,
          f"(bell={b_mj:.4f}, leap={l_mj:.3f}, dj={dj_mj:.1f})")

    # 6. Existing teacher scores leap near 1.0
    def oracle_S(fr, on, off, fresh, ws):
        out = [w.teacher() for w in ws]
        return np.array([o[0] for o in out], bool), np.array([o[1] for o in out]), np.array([w.pos for w in ws])
    rS = run_hand_bench("S", oracle_S, B=60, T=1500)
    check("existing teacher scores leap near 1.0", rS["leap_mean"] > 0.75,
          f"(V2={rS['V2_hit_within_2s_pct']}%, bell={rS['bell_mean']}, leap={rS['leap_mean']}, dj={rS['dim_jerk_median']})")

    # 7. H0: S-mj teacher AND H spring-hand inverse-dynamics teacher both reach V2 >= 98% and bell >= 0.95!
    def oracle_Smj(fr, on, off, fresh, ws):
        out = [w.teacher_mj_vel() for w in ws]
        return np.array([o[0] for o in out], bool), np.array([o[1] for o in out]), np.array([w.pos for w in ws])
    rSmj = run_hand_bench("Smj", oracle_Smj, B=100, T=1500)
    check("H0 S-mj teacher: V2 >= 98% and bell >= 0.95", rSmj["V2_hit_within_2s_pct"] >= 98.0 and rSmj["bell_mean"] >= 0.95,
          f"(V2={rSmj['V2_hit_within_2s_pct']}%, bell={rSmj['bell_mean']}, leap={rSmj['leap_mean']}, dj={rSmj['dim_jerk_median']})")

    def oracle_H(fr, on, off, fresh, ws):
        out = [w.teacher_hand_lines() for w in ws]
        return np.array([o[0] for o in out], bool), np.array([o[1] for o in out]), np.array([w.pos for w in ws])
    rH = run_hand_bench("H", oracle_H, B=100, T=1500)
    check("H0 spring-hand teacher: V2 >= 98% and bell >= 0.95", rH["V2_hit_within_2s_pct"] >= 98.0 and rH["bell_mean"] >= 0.95,
          f"(V2={rH['V2_hit_within_2s_pct']}%, bell={rH['bell_mean']}, leap={rH['leap_mean']}, dj={rH['dim_jerk_median']})")

    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "eval_S", "all", "test"))
    ap.add_argument("--arm", default="H", choices=("S", "Smj", "H"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--K", type=float, default=K_SPRING)
    ap.add_argument("--gpu-mem-gb", type=float, default=2.0)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "selftest":
        sys.exit(selftest())
    if o.cmd == "eval_S":
        for s in (1, 2, 3):
            eval_arm("S", s, dev)
        print("exit=0", flush=True)
        sys.exit(0)
    net = None
    if o.cmd == "all":
        net = train_arm(o.arm, o.seed, dev, updates=o.updates, K=o.K)
    eval_arm(o.arm, o.seed, dev, net=net, K=o.K)
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
