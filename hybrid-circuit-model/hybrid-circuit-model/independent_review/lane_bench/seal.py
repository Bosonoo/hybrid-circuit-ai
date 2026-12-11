"""Write-and-seal hold points (11 December 2026; pass_marks_write_and_seal.txt; proposal_write_and_seal.md).

Tests whether hold points (capacitors behind series switches) can learn to open for a write and seal shut across
growing gaps (0.2 -> 0.5 -> 1 -> 2 s) with distractor symbols, then generalize without retraining to:
  T0: 0.2 s quiet gap (base capacity)
  T1: 10 s quiet gap (500 beats)
  T2: 60 s quiet gap (3,000 beats)
  T3: 2 s gap with 20 distractor symbols (store lane off)
  T4: 5 s quiet gap with 0.01 V noise per beat (0.02 on GRU)

Arms (16 inner + 16 hold points, or matched trainable count for G):
  arm1  hold_points.py's circuit (switches start ~half open)
  arm2  switches start shut (a = 12, thr = 0.94 -> ~0.005 open at 0.5 V, >= 0.5 at 1.0 V)
  arm3  exact-zero switch clamp(a*v + b, 0, 1) with stand-in gradient (1 + gamma*|u|)^-2 outside [0, 1]
  arm4  arm3 + positive self-feedback latch on hold points, annealed from 0 -> FB_MAX over second half of practice
  arm4c arm4 with full feedback FB_MAX from update 0 (seed 1 control)
  armG  NoisyGRU matched trainable count, update gate z started at keep (bias +3)

Usage (from lane_bench/, using CPU python):
  python -I -B -u seal.py selftest
  python -I -B -u seal.py timing
  python -I -B -u seal.py <arm1|arm2|arm3|arm4|arm4c|armG> --seed 1 [--updates 6000] [--threads 2]
  python -I -B    seal.py digest [folder]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hold_points as hp  # noqa: E402
import lane_bench as lb  # noqa: E402
import memory_density as md  # noqa: E402
from exp.exp6_circuit_native_architectures import _TINY  # noqa: E402

K = md.K                                  # 16 symbols
LOAD = 8                                  # 32 bits offered
READ = md.READ                            # 3 read-back beats
STAGES = (10, 25, 50, 100)                # 0.2 s -> 0.5 s -> 1 s -> 2 s
MAX_STAGE_UPDATES = 1500
MAX_UPDATES = 6000
DIST_P = 0.2                              # distractor chance per gap beat on distractor half
FB_MAX = 0.10                             # full self-feedback conductance on hold points (snaps 0/1 under 0.01 V noise)
SURROGATE_GAMMA = 2.0
OUT = HERE / "results" / "write_and_seal"


class _ZeroClampSwitch(torch.autograd.Function):
    """Exact-zero switch clamp(u, 0, 1) with smooth stand-in gradient (1 + gamma*|dist|)^-2 outside [0, 1]."""

    @staticmethod
    def forward(ctx, u, gamma):
        ctx.save_for_backward(u)
        ctx.gamma = float(gamma)
        return u.clamp(0.0, 1.0)

    @staticmethod
    def backward(ctx, grad_out):
        (u,) = ctx.saved_tensors
        g = ctx.gamma
        dist = torch.where(u < 0.0, -u, torch.where(u > 1.0, u - 1.0, torch.zeros_like(u)))
        slope = torch.where((u >= 0.0) & (u <= 1.0), torch.ones_like(u), (1.0 + g * dist).pow(-2))
        return grad_out * slope, None


def exact_zero_switch(u, gamma=SURROGATE_GAMMA):
    return _ZeroClampSwitch.apply(u, gamma)


# ------------------------------------------------------------------------------------ networks
class SealCircuit(hp.HoldCircuit):
    """HoldCircuit extended with arms 1..4 (start shut, exact zero + surrogate grad, annealed self-feedback)."""

    def __init__(self, arm, n_in, n_inner, n_hold, n_out, seed, dev, noise=0.0):
        super().__init__(n_in, n_inner, n_hold, n_out, seed, dev, noise)
        self.arm = arm
        self.fb_gain = FB_MAX if arm == "arm4c" else 0.0
        self.trace_raw = None
        with torch.no_grad():
            if arm == "arm2":
                # Starts ~0.005 open at 0.5 V rest, >= 0.5 open at 1.0 V (a=12, thr=0.94 -> 0.00506 at 0.5, 0.673 at 1.0)
                self.sw_a.fill_(12.0)
                self.sw_b.fill_(-12.0 * 0.94)
            elif arm in ("arm3", "arm4", "arm4c"):
                # Starts exactly 0 at 0.5 V rest (u = 2*(0.5 - 0.65) = -0.30), >= 0.5 at 1.0 V (u = 0.70)
                self.sw_a.fill_(2.0)
                self.sw_b.fill_(-2.0 * 0.65)

    def _switch(self, v_ctrl):
        p = self._sp
        u = torch.addcmul(p["sb"], p["sa"], v_ctrl)
        if self.arm in ("arm3", "arm4", "arm4c"):
            return exact_zero_switch(u, SURROGATE_GAMMA)
        return torch.sigmoid(u)

    def _cpass(self, vg, v, I, k, record=False):
        p = self._sp
        s = torch.sigmoid(torch.addcmul(p["b"], p["a"], vg.repeat(1, 2)))
        R = s @ p["Wc"].T
        sw = self._switch(vg[:, p["ctrl"]])
        if record and self.trace is not None:
            self.trace.append(sw.detach().mean(0))
        if record and self.trace_raw is not None:
            self.trace_raw.append(sw.detach())
        m = torch.cat([torch.ones(sw.shape[0], p["plain"], device=sw.device, dtype=sw.dtype), sw], 1).repeat(1, 2)
        G = R * m + p["g0c"]
        n = G.shape[1] // 2
        up = G[:, :n]
        dn = G[:, n:]
        if self.fb_gain > 0.0:
            nh = self.n_hold
            vh = vg[:, n - nh:n]
            fb_up = self.fb_gain * torch.sigmoid(12.0 * (vh - 0.55))
            fb_dn = self.fb_gain * torch.sigmoid(-12.0 * (vh - 0.45))
            pad_z = torch.zeros(vg.shape[0], n - nh, device=vg.device, dtype=vg.dtype)
            up = up + torch.cat([pad_z, fb_up], 1)
            dn = dn + torch.cat([pad_z, fb_dn], 1)
        total = up + dn
        x = total * k
        # Exact singularity-free phi(x) = (e^x - 1) / x (eliminates 0/0 NaN in backward when exact-zero switch shuts!)
        small = x.abs() < 1e-4
        x_safe = torch.where(small, torch.ones_like(x), x)
        phi = torch.where(small, 1.0 + x * (0.5 + x * (1.0 / 6.0)), torch.expm1(x_safe) / x_safe)
        return v - (k * phi) * ((up + I) - total * v)

    def max_write_conductance(self):
        """Largest total write conductance (sum of incoming up+dn links at full openness) on hold points."""
        self.prepare()
        p = self._sp
        nc, nh = self.n_in + self.n_hid, self.n_hold
        W_up = p["Wc"][nc - nh:nc]
        W_dn = p["Wc"][2 * nc - nh:2 * nc]
        return float((W_up.sum(1) + W_dn.sum(1)).max().item())

    def trainable_count(self):
        """Exact count of active (unmasked) trainable weights + per-node/switch params."""
        mask = self.gc.mask_up
        # 2*mask links + w_bias(N) + w_leak(N) + a(2N) + b(2N) + c(N) + sw_a(nh) + sw_b(nh) + in_gain + beta
        return int(2 * mask.sum().item() + 7 * self.N + 2 * self.n_hold + 2)


class KeepGRU(md.NoisyGRU):
    """NoisyGRU with update gate bias started at +3 (keep)."""

    def __init__(self, n_in, n_hid, n_out, seed, dev, noise=0.0):
        super().__init__(n_in, n_hid, n_out, seed, dev, noise)
        with torch.no_grad():
            # PyTorch GRUCell gates are [r, z, n], with h' = (1 - z) * n + z * h -> +3 on z starts at ~0.953 keep
            self.cell.bias_hh[n_hid:2 * n_hid].fill_(3.0)
            self.cell.bias_ih[n_hid:2 * n_hid].zero_()

    def trainable_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def matched_gru_hidden(target_params, n_in, n_out):
    best_h, best_diff = 8, 10**9
    for h in range(8, 256):
        c = 3 * (n_in * h + h * h + 2 * h) + (h + 1) * n_out
        if abs(c - target_params) < best_diff:
            best_h, best_diff = h, abs(c - target_params)
    return best_h


# ------------------------------------------------------------------------------------ task
class SealTask:
    """Load-8 store task with store lane, distractors in gap, and variable/staged gaps."""

    S = 1

    def __init__(self, dev, L=LOAD, read=READ):
        self.dev, self.L, self.read = dev, L, read
        self.n_in = K + 2           # 16 symbol lanes + store lane (16) + read-back lane (17)
        self.n_out = L * K
        self.lit = 1.0
        self.mark_len = L

    def describe(self):
        return dict(load=self.L, symbols=K, bits_offered=self.L * math.log2(K),
                    stages=list(STAGES), read_beats=self.read, lanes_in=self.n_in, readout_points=self.n_out)

    def batch(self, B, gen, gap, distractor_p=0.0, n_distractors=None, half_distractors=False):
        """Build (s, x) for a fixed gap length.
        - distractor_p > 0: each gap beat gets a random symbol (store lane 0) with chance distractor_p
          (if half_distractors=True, only half the rows get distractors, the other half quiet).
        - n_distractors is not None: exact count of random gap beats per row carry a random distractor symbol.
        """
        s = torch.randint(K, (B, self.L), generator=gen, device=self.dev)
        T = self.L + gap + self.read
        x = torch.zeros(B, T, self.n_in, device=self.dev)
        x[:, :self.L, :K] = F.one_hot(s, K).float()
        x[:, :self.L, K] = 1.0                              # store lane lit ONLY during the L store beats
        if n_distractors is not None and n_distractors > 0 and gap > 0:
            nd = min(n_distractors, gap)
            scores = torch.rand(B, gap, generator=gen, device=self.dev)
            idx = scores.topk(nd, dim=1).indices            # (B, nd) distinct beats in gap
            dsym = torch.randint(K, (B, nd), generator=gen, device=self.dev)
            b_idx = torch.arange(B, device=self.dev)[:, None].expand(B, nd)
            x[b_idx, self.L + idx, dsym] = 1.0              # store lane stays 0
        elif distractor_p > 0.0 and gap > 0:
            fire = torch.rand(B, gap, generator=gen, device=self.dev) < distractor_p
            if half_distractors:
                use_row = torch.arange(B, device=self.dev) < (B // 2)
                fire = fire & use_row[:, None]
            dsym = torch.randint(K, (B, gap), generator=gen, device=self.dev)
            one = F.one_hot(dsym, K).float() * fire[..., None].float()
            x[:, self.L:self.L + gap, :K] = one
        x[:, self.L + gap:, K + 1] = 1.0                    # read-back lane
        return s, x

    def roll(self, net, x, n_sub):
        net.prepare()
        st = net.start(x.shape[0])
        for t in range(x.shape[1]):
            st = net.beat(st, x[:, t], n_sub)
        return net.to_logits(net.out(st)).view(-1, self.L, K)

    @torch.no_grad()
    def test(self, net, gap, n=2048, n_sub=None, n_distractors=None, noise=0.0, chunk=512, seed_offset=0):
        gen = torch.Generator(device=self.dev).manual_seed(888_000 + gap + seed_offset)
        old_noise = getattr(net, "noise", 0.0)
        old_ngen = getattr(net, "noise_gen", None)
        net.noise = float(noise)
        if old_ngen is not None:
            net.noise_gen = torch.Generator(device=self.dev).manual_seed(999_000 + gap + seed_offset)
        try:
            n_sub = lb.substeps(net, self) if n_sub is None else n_sub
            right = torch.zeros(self.L, dtype=torch.float64)
            whole, ce = 0, 0.0
            for i in range(0, n, chunk):
                s, x = self.batch(min(chunk, n - i), gen, gap, n_distractors=n_distractors)
                lg = self.roll(net, x, n_sub)
                hit = lg.argmax(-1) == s
                right += hit.double().sum(0).cpu()
                whole += int(hit.all(1).sum())
                ce += float(F.cross_entropy(lg.reshape(-1, K).double(), s.reshape(-1), reduction="sum"))
        finally:
            net.noise = old_noise
            if old_ngen is not None:
                net.noise_gen = old_ngen
        acc = (right / n).tolist()
        bits = sum(md.fano_bits(p) for p in acc)
        offered = self.L * math.log2(K)
        return dict(bits_held=round(bits, 3), bits_offered=offered,
                    bits_per_inner_point=round(bits / net.n_hid, 4),
                    bits_from_probabilities=round(max(0.0, offered - ce / n / math.log(2.0)), 3),
                    symbols_right_pct=round(100.0 * float(np.mean(acc)), 2),
                    words_right_pct=round(100.0 * whole / n, 2), n=n)

    @torch.no_grad()
    def switch_stats(self, net, gap=100, n=256, n_sub=4, n_distractors=None):
        """Median openness during gap beats and largest openness during store beats."""
        gen = torch.Generator(device=self.dev).manual_seed(555_000 + gap + (n_distractors or 0))
        _, x = self.batch(n, gen, gap, n_distractors=n_distractors)
        net.trace_raw = []
        try:
            self.roll(net, x, n_sub)
            tr = torch.stack(net.trace_raw)                 # (beats * n_sub, B, n_hold)
        finally:
            net.trace_raw = None
        per_beat = tr.view(x.shape[1], n_sub, n, -1).mean(1)  # (beats, B, n_hold)
        store = per_beat[:self.L]
        g = per_beat[self.L:self.L + gap]
        read = per_beat[self.L + gap:]
        return dict(
            store_max=round(float(store.max()), 4),
            store_mean=round(float(store.mean()), 4),
            gap_median=round(float(g.median()), 5),
            gap_mean=round(float(g.mean()), 5),
            read_mean=round(float(read.mean()), 4),
        )


def build(arm, seed, dev):
    torch.manual_seed(seed)
    task = SealTask(dev, LOAD, READ)
    if arm == "armG":
        ref = SealCircuit("arm1", task.n_in, hp.INNER, hp.HOLD, task.n_out, seed, dev, noise=0.0)
        h = matched_gru_hidden(ref.trainable_count(), task.n_in, task.n_out)
        net = KeepGRU(task.n_in, h, task.n_out, seed, dev, noise=0.0)
        return task, net
    return task, SealCircuit(arm, task.n_in, hp.INNER, hp.HOLD, task.n_out, seed, dev, noise=0.0)


def train_seal(arm, task, net, seed, max_updates, batch, dev, say):
    """Staged training: 0.2 -> 0.5 -> 1 -> 2 s, 25% batch from earlier stages, 50% distractor rows,
    advance when held bits at current gap >= 75% of best at 0.2 s or after 1,500 updates in stage."""
    net.refresh_rest()
    opt = torch.optim.Adam([dict(g, base_lr=g["lr"]) for g in net.groups()])
    gen = torch.Generator(device=dev).manual_seed(1000 + seed)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, 2, max_updates + 1)

    stage = 0
    stage_u = 0
    best_02 = 0.0
    stage_transitions = [dict(stage=0, gap=STAGES[0], at_update=0)]
    curve = []
    recent = []
    t0 = time.perf_counter()

    for u in range(max_updates):
        # Cosine tail over last 20%
        frac = u / max(1, max_updates)
        decay = 1.0 if frac < 0.8 else 0.5 * (1.0 + math.cos(math.pi * (frac - 0.8) / 0.2))
        scale = 0.1 + 0.9 * decay
        for grp in opt.param_groups:
            grp["lr"] = grp["base_lr"] * scale

        # Arm 4 feedback annealing: 0 for first half, linear ramp 0 -> FB_MAX over second half
        if arm == "arm4":
            half = max_updates // 2
            net.fb_gain = 0.0 if u < half else FB_MAX * (u - half) / max(1, max_updates - 1 - half)

        n_sub = lb.substeps(net, task, pick[u])
        opt.zero_grad(set_to_none=True)

        # 75% current stage, 25% replay of earlier stages (when stage > 0)
        if stage == 0:
            s, x = task.batch(batch, gen, STAGES[0], distractor_p=DIST_P, half_distractors=True)
            loss = F.cross_entropy(task.roll(net, x, n_sub).reshape(-1, K), s.reshape(-1))
            loss.backward()
            loss_val = float(loss.item())
        else:
            b_cur = (batch * 3) // 4
            b_old = batch - b_cur
            old_gap = STAGES[int(rng.integers(0, stage))]
            s1, x1 = task.batch(b_cur, gen, STAGES[stage], distractor_p=DIST_P, half_distractors=True)
            l1 = F.cross_entropy(task.roll(net, x1, n_sub).reshape(-1, K), s1.reshape(-1)) * (b_cur / batch)
            l1.backward()
            s2, x2 = task.batch(b_old, gen, old_gap, distractor_p=DIST_P, half_distractors=True)
            l2 = F.cross_entropy(task.roll(net, x2, n_sub).reshape(-1, K), s2.reshape(-1)) * (b_old / batch)
            l2.backward()
            loss_val = float(l1.item() + l2.item())

        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        recent.append(loss_val)
        stage_u += 1

        if (u + 1) % 100 == 0 or u + 1 == max_updates:
            r0 = task.test(net, STAGES[0], n=256)
            best_02 = max(best_02, r0["bits_held"])
            rcur = r0 if stage == 0 else task.test(net, STAGES[stage], n=256)
            rec = dict(update=u + 1, stage=stage, gap=STAGES[stage], loss=round(float(np.mean(recent)), 4),
                       bits_02=r0["bits_held"], bits_cur=rcur["bits_held"],
                       fb=round(getattr(net, "fb_gain", 0.0), 4))
            curve.append(rec)
            recent = []
            say(f"  upd {u + 1:4d}/{max_updates} stg={stage}(g={STAGES[stage]}) loss={rec['loss']:.4f} "
                f"b0.2={r0['bits_held']:.1f} bCur={rcur['bits_held']:.1f} fb={rec['fb']:.3f} | {time.perf_counter() - t0:.0f}s")
            # Check stage advance
            if stage < len(STAGES) - 1:
                thresh = 0.75 * best_02
                if (best_02 >= 4.0 and rcur["bits_held"] >= thresh and stage_u >= 200) or stage_u >= MAX_STAGE_UPDATES:
                    stage += 1
                    stage_u = 0
                    stage_transitions.append(dict(stage=stage, gap=STAGES[stage], at_update=u + 1,
                                                  bits_02=r0["bits_held"], bits_prev=rcur["bits_held"]))
                    say(f"    -> advancing to stage {stage} (gap={STAGES[stage]} beats) at upd {u + 1}")

    return curve, stage_transitions, round(time.perf_counter() - t0, 1)


def full_eval(arm, task, net):
    out = dict(
        T0_02s=task.test(net, gap=10, n=2048),
        T1_10s=task.test(net, gap=500, n=2048),
        T2_60s=task.test(net, gap=3000, n=1024, chunk=256),
        T3_2s_dist20=task.test(net, gap=100, n=2048, n_distractors=20),
        T4_5s_noise=task.test(net, gap=250, n=2048, noise=0.01),
    )
    if net.kind == "circuit":
        out["T0_8steps"] = task.test(net, gap=10, n=1024, n_sub=8)
        out["switches_quiet_2s"] = task.switch_stats(net, gap=100, n=256, n_distractors=None)
        out["switches_dist20_2s"] = task.switch_stats(net, gap=100, n=256, n_distractors=20)
        out["max_write_conductance"] = round(net.max_write_conductance(), 4)
        out["final_fb_gain"] = round(net.fb_gain, 4)
    return out


# ------------------------------------------------------------------------------------ selftest
def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cpu"
    task = SealTask(dev, LOAD, READ)

    # 1. shut switch passes exact 0 conductance (arm3)
    net3 = SealCircuit("arm3", task.n_in, hp.INNER, hp.HOLD, task.n_out, 1, dev)
    net3.prepare()
    v_rest = torch.full((4, net3.n_in + net3.n_hid), 0.5)
    sw0 = net3._switch(v_rest[:, net3._sp["ctrl"]])
    check("arm3 shut switch passes exact 0 conductance at rest", float(sw0.abs().max()) == 0.0,
          f"(max {float(sw0.abs().max()):.1e})")
    sw1 = net3._switch(torch.ones_like(v_rest[:, net3._sp["ctrl"]]))
    check("arm3 switch opens >= 0.5 when controller is at 1.0 V", float(sw1.min()) >= 0.5,
          f"(min {float(sw1.min()):.3f})")

    # 2. arm2 starts ~0.005 open at rest and >= 0.5 at 1.0 V
    net2 = SealCircuit("arm2", task.n_in, hp.INNER, hp.HOLD, task.n_out, 1, dev)
    net2.prepare()
    s2_0 = float(net2._switch(v_rest[:, net2._sp["ctrl"]]).mean())
    s2_1 = float(net2._switch(torch.ones_like(v_rest[:, net2._sp["ctrl"]])).mean())
    check("arm2 starts ~0.005 open at rest and >= 0.5 at 1.0 V", 0.003 < s2_0 < 0.008 and s2_1 >= 0.5,
          f"(rest {s2_0:.5f}, high {s2_1:.3f})")

    # 3. stand-in gradient is non-zero below threshold
    u = torch.tensor([-0.5, -2.0], requires_grad=True)
    y = exact_zero_switch(u, SURROGATE_GAMMA)
    y.sum().backward()
    want_g = (1.0 + SURROGATE_GAMMA * torch.tensor([0.5, 2.0])).pow(-2)
    check("stand-in gradient is non-zero and exact below threshold",
          float(y.abs().max()) == 0.0 and float((u.grad - want_g).abs().max()) < 1e-6,
          f"(grads {u.grad.tolist()})")

    # 4. latch at full feedback holds 0 and 1 through 60 s with 0.01 V noise
    net4 = SealCircuit("arm4c", task.n_in, hp.INNER, hp.HOLD, task.n_out, 1, dev, noise=0.01)
    with torch.no_grad():
        net4.sw_a.zero_()
        net4.sw_b.fill_(-10.0)          # switch locked shut at exact 0
        net4.refresh_rest()
        net4.prepare()
        q0 = net4.n_in + net4.n_inner
        q1 = q0 + net4.n_hold
        v = net4.rest.expand(64, -1).clone()
        bits = torch.randint(0, 2, (64, net4.n_hold), generator=torch.Generator().manual_seed(7)).float()
        v[:, q0:q1] = bits
        x0 = torch.zeros(64, task.n_in)
        for _ in range(3000):           # 60 s at 50 Hz
            v = net4.beat(v, x0, 4)
        acc = float(((v[:, q0:q1] > 0.5).float() == bits).float().mean())
        sep = float((v[:, q0:q1][bits > 0.5].mean() - v[:, q0:q1][bits < 0.5].mean()))
    check("latch at full feedback holds 0 and 1 through 60 s with 0.01 V noise", acc == 1.0 and sep > 0.9,
          f"(acc {100 * acc:.2f}%, mean separation {sep:.4f} V)")

    # 5. distractor beats never light the store lane
    _, xd = task.batch(128, torch.Generator().manual_seed(3), gap=100, n_distractors=20)
    store_gap = float(xd[:, LOAD:LOAD + 100, K].abs().max())
    dist_cnt = xd[:, LOAD:LOAD + 100, :K].sum((1, 2))
    check("distractor beats never light store lane and exact count=20",
          store_gap == 0.0 and bool((dist_cnt == 20).all()) and float(xd[:, :LOAD, K].min()) == 1.0,
          f"(store_gap={store_gap}, dist_min={int(dist_cnt.min())}, dist_max={int(dist_cnt.max())})")

    # 6. arm1 on old task (no store lane, no distractors, 10-beat gap) equals hold_points.py's numbers
    t_old = md.StoreTask(dev, 4)
    h_old = hp.HoldCircuit(t_old.n_in, hp.INNER, hp.HOLD, t_old.n_out, 2, dev)
    s_old = SealCircuit("arm1", t_old.n_in, hp.INNER, hp.HOLD, t_old.n_out, 2, dev)
    h_old.refresh_rest()
    s_old.refresh_rest()
    _, x_old = t_old.batch(32, torch.Generator().manual_seed(11))
    with torch.no_grad():
        diff = float((t_old.roll(h_old, x_old, 4) - t_old.roll(s_old, x_old, 4)).abs().max())
    check("arm1 on old task equals hold_points.py exactly", diff < 1e-6, f"(max diff {diff:.1e})")

    # 7. Arm G matched trainable count and update gate initialized at keep (~0.95)
    t_g, netG = build("armG", 1, dev)
    _, net1 = build("arm1", 1, dev)
    rel_p = abs(netG.trainable_count() - net1.trainable_count()) / net1.trainable_count()
    with torch.no_grad():
        h0 = torch.ones(8, netG.n_hid)
        h1 = netG.beat(h0, torch.zeros(8, t_g.n_in), 1)
        keep_frac = float((h1 - h0).abs().mean())
    check("armG matches trainable count within 5% and update gate starts at keep",
          rel_p < 0.05 and keep_frac < 0.15,
          f"(armG {netG.trainable_count():,} [H={netG.n_hid}] vs arm1 {net1.trainable_count():,}; 1-step drift {keep_frac:.4f})")

    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def timing():
    torch.set_num_threads(2)
    dev = "cpu"
    print("seconds per update at 2 threads, 64 strings (gap=10 / gap=100)")
    for arm in ("arm1", "arm3", "arm4", "armG"):
        task, net = build(arm, 1, dev)
        net.refresh_rest()
        if arm == "arm4":
            net.fb_gain = FB_MAX
        opt = torch.optim.Adam([dict(g) for g in net.groups()])
        gen = torch.Generator().manual_seed(0)
        res = []
        for gap in (10, 100):
            ts = []
            for u in range(4):
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                s, x = task.batch(64, gen, gap, distractor_p=DIST_P, half_distractors=True)
                loss = F.cross_entropy(task.roll(net, x, lb.substeps(net, task, u % 2)).reshape(-1, K), s.reshape(-1))
                loss.backward()
                opt.step()
                ts.append(time.perf_counter() - t0)
            res.append(float(np.mean(ts[1:])))
        print(f"  {arm:6s}: gap10={res[0]:.3f} s/upd, gap100={res[1]:.3f} s/upd  (params {net.trainable_count():,})", flush=True)
    return 0


def digest(folder):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("seal_*.json"))]
    if not rows:
        print("no seal results yet")
        return 0
    rows.sort(key=lambda r: (r["arm"], r["seed"]))
    hdr = f"{'name':<16}{'T0':>6}{'T1(10s)':>8}{'T2(60s)':>8}{'T3(d20)':>8}{'T4(noi)':>8}{'swGap':>8}{'swStr':>7}{'min':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        f = r["final"]
        sw = f.get("switches_dist20_2s") or {}
        sg = f"{sw['gap_median']:.4f}" if sw else "-"
        ss = f"{sw['store_max']:.3f}" if sw else "-"
        print(f"{r['name']:<16}{f['T0_02s']['bits_held']:>6.1f}{f['T1_10s']['bits_held']:>8.1f}"
              f"{f['T2_60s']['bits_held']:>8.1f}{f['T3_2s_dist20']['bits_held']:>8.1f}"
              f"{f['T4_5s_noise']['bits_held']:>8.1f}{sg:>8}{ss:>7}{r['seconds']/60:>6.1f}")
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("selftest", "timing"):
        torch.set_num_threads(1)
        sys.exit(selftest() if sys.argv[1] == "selftest" else timing())
    if len(sys.argv) > 1 and sys.argv[1] == "digest":
        sys.exit(digest(sys.argv[2] if len(sys.argv) > 2 else OUT))
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=("arm1", "arm2", "arm3", "arm4", "arm4c", "armG"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=MAX_UPDATES)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=str(OUT))
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    dev = "cpu"
    name = f"seal_{o.arm}_s{o.seed}"
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = lambda msg: print(msg, flush=True)  # noqa: E731
    task, net = build(o.arm, o.seed, dev)
    say(f"[{name}] trainable={net.trainable_count():,}, updates={o.updates}, batch={o.batch}, threads={o.threads}")
    curve, trans, secs = train_seal(o.arm, task, net, o.seed, o.updates, o.batch, dev, say)
    t0 = time.perf_counter()
    final = full_eval(o.arm, task, net)
    eval_secs = round(time.perf_counter() - t0, 1)
    res = dict(name=name, arm=o.arm, seed=o.seed, updates=o.updates, batch=o.batch, threads=o.threads,
               trainable=net.trainable_count(), seconds=secs, eval_seconds=eval_secs,
               task=task.describe(), stage_transitions=trans, curve=curve, final=final)
    (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"  => [{name}] {secs:.0f}s (+{eval_secs:.0f}s eval): T0={final['T0_02s']['bits_held']} "
        f"T1={final['T1_10s']['bits_held']} T2={final['T2_60s']['bits_held']} "
        f"T3={final['T3_2s_dist20']['bits_held']} T4={final['T4_5s_noise']['bits_held']}")
    say("exit=0")


if __name__ == "__main__":
    main()
