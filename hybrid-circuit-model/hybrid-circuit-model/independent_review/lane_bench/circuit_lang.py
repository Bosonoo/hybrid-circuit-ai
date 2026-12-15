"""CL1: a language circuit with a loop (15 December 2026)
Marks and predictions, written before any run: pass_marks_cl1_loop_language.txt.

The language core the project has (scaling_check.py's L2LM) is a cascade: every cell is driven only by cells below
it, and what it remembers is what its capacitor has not yet leaked. Told facts were kept beside it, in a notebook
and a copy path. The cups game (CS1 to CS2i) showed what a loop of tied links can do with state. Here that loop
reads and writes text, one character a beat, and has to keep what it is told inside itself.

  TL   CS2g's K3 at language size: input cells that see the character, one looped layer of tied links read through
       centred gates, output cells. No notebook, no copy path.
  TH   TL with CS4's hold switch on every looped cell, at the same count of trained numbers (so fewer cells).
  GRU  lang/baselines.py's GRULM, one layer, the same count of trained numbers.
  L2   scaling_check.py's L2LM, the present language core, with no notebook, the same count of trained numbers.
The text is talk_world.py's: short typed conversations whose replies follow from what was said. A reply is right
only if every character of it is right.

The arithmetic of TL is K3's and that of TH is CS4's H3, small step for small step (selftest 1). It is arranged so
that the big products are made once a beat: the looped cells' register is fixed for the beat, and the input cells
do not depend on the loop, so they are worked out for a whole stretch of text at once.

usage (from lane_bench/):
  python -I -B -u circuit_lang.py check
  python -I -B -u circuit_lang.py run --arm TH --seed 1 [--lr 0.02]
  python -I -B -u circuit_lang.py run --arm TH --seed 7 --lr 0.05 --tag pilot --stop 600
  python -I -B -u circuit_lang.py pilot [--jobs 4]     the ten pilot runs, then the rates the marked runs use
  python -I -B -u circuit_lang.py pilot2 [--jobs 4]    the pilot's extension upward (pass marks, NOTE 1)
  python -I -B -u circuit_lang.py all [--jobs 4]       the twelve marked runs, then the digest
  python -I -B -u circuit_lang.py digest
  python -I -B -u circuit_lang.py say --arm TH --seed 1
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_state as cs  # noqa: E402
import circuit_state2c as c2c  # noqa: E402
import layered as ly  # noqa: E402
import talk_world as tw  # noqa: E402
from lang.baselines import GRULM, matched_hidden  # noqa: E402
from model.circuit import K_MAX  # noqa: E402

OUT = HERE / "results" / "circuit_lang"
NETS = Path.home() / "Documents" / "data" / "talk_world"     # trained networks, outside the repository
MARKS = "pass_marks_cl1_loop_language.txt"
ARMS = ("TL", "TH", "GRU", "L2")
SEEDS = (1, 2, 3)
V = tw.V
TARGET = 1_000_000                                           # trained numbers an arm
N_IN = 128                                                   # input cells
A_GAIN = c2c.GAIN_K * math.sqrt(5)                           # the input cells' gate gain: the cups game's (5 lanes)
B, L, UPDATES = 64, 256, 6000                                # 64 readers, 256 characters an update
LR = dict(TL=0.02, TH=0.02, GRU=0.002, L2=0.02)              # starting rates if there has been no pilot
PILOT_SEED, PILOT_STOP = 7, 600
PILOT_RATES = dict(TL=(0.008, 0.02, 0.05), TH=(0.008, 0.02, 0.05), GRU=(0.002, 0.005), L2=(0.02, 0.05))
PILOT_MORE = dict(TL=(0.125, 0.3), TH=(0.125, 0.3), GRU=(0.0125, 0.03), L2=(0.125, 0.3))    # MARKS, NOTE 1
CAL_B, CAL_T, CAL_FROM, CAL_PASSES = 64, 64, 16, 3
OPEN_ARG = 2.0
TEST_B, TEST_CHARS, BENCH_SEED = 64, 32_000, 7
S_SUB, DT_SUB = cs.S_SUB, cs.DT_SUB
CAP_LO, CAP_HI = 0.002, 2.0
LOG_SPAN = math.log(CAP_HI / CAP_LO)
LN2 = math.log(2.0)


def _logit(p):
    return math.log(p / (1.0 - p))


def _cap_param(C):
    """The number c that layered.py turns into the capacitance C: C = CAP_LO exp(sigmoid(c) LOG_SPAN)."""
    u = (torch.log(C / CAP_LO) / LOG_SPAN).clamp(1e-5, 1.0 - 1e-5)
    return torch.log(u / (1.0 - u))


def _cap(c):
    return CAP_LO * torch.exp(torch.sigmoid(c) * LOG_SPAN)


def _mid(v):
    return 0.5 * (v[:, :-1] + v[:, 1:])


# ------------------------------------------------------------------------------------ the looped circuit
def _beat(vc, GAt, W2r, reg_rest, kC, gk, gc):
    """One beat of the looped cells. vc: their voltages at the end of the beat before (the register). GAt: what the
    input cells and the fixed links give them at each small step, (B, S, 2n). The S small steps
    v <- a v + b are worked together: with P_s the product of a up to step s, v_s = P_s (v_0 + sum_j<=s b_j / P_j).
    Returns the new voltages and the voltages midway through each small step."""
    n = vc.shape[1]
    rr = torch.sigmoid(gk * (vc - gc))
    G = GAt + torch.addmm(reg_rest, rr, W2r)[:, None, :]
    up = G[..., :n]
    tot = up + G[..., n:]
    log_a = -tot * kC
    logP = torch.cumsum(log_a, 1)
    P = torch.exp(logP)
    v = P * (vc[:, None, :] + torch.cumsum(-torch.expm1(log_a) * up / tot * torch.exp(-logP), 1))
    return v[:, -1], 0.5 * (torch.cat([vc[:, None, :], v[:, :-1]], 1) + v)


def _beat_hold(vc, GAt, UAt, W2r, reg_rest, kC, gk, gc, Whr, h_reg_rest, inv_tot_h, hk, hc):
    """_beat with the hold switch: each cell's small step is taken m times as fast, m the switch's gate. Also returns
    the gates and the control voltages, (B, S, n)."""
    n = vc.shape[1]
    rr = torch.sigmoid(gk * (vc - gc))
    G = GAt + torch.addmm(reg_rest, rr, W2r)[:, None, :]
    up = G[..., :n]
    tot = up + G[..., n:]
    u = (UAt + torch.addmm(h_reg_rest, rr, Whr)[:, None, :]) * inv_tot_h
    m = torch.sigmoid(hk * (u - hc))
    log_a = -tot * kC * m
    logP = torch.cumsum(log_a, 1)
    P = torch.exp(logP)
    v = P * (vc[:, None, :] + torch.cumsum(-torch.expm1(log_a) * up / tot * torch.exp(-logP), 1))
    return v[:, -1], 0.5 * (torch.cat([vc[:, None, :], v[:, :-1]], 1) + v), m, u


def _beat_plain(vc, G, kC, m):
    """The same small steps for the cases worked outside the two functions above: the loop cut, or every switch held
    at one value. G: (B, S, 2n), everything the cell's links give it; m: None or the switches' gates."""
    n = vc.shape[1]
    up = G[..., :n]
    tot = up + G[..., n:]
    log_a = -tot * kC if m is None else -tot * kC * m
    logP = torch.cumsum(log_a, 1)
    P = torch.exp(logP)
    v = P * (vc[:, None, :] + torch.cumsum(-torch.expm1(log_a) * up / tot * torch.exp(-logP), 1))
    return v[:, -1], 0.5 * (torch.cat([vc[:, None, :], v[:, :-1]], 1) + v)


FAST = dict(on=False)


def fast(on=True):
    """Have PyTorch compile the two beat functions (the same arithmetic, fused into fewer GPU calls), or go back to
    them as written. Off by default. Practice may use it; every test and typed session is run with it off. The
    selftest times both and checks that they agree."""
    if on and "beat" not in FAST:
        FAST.update(beat=torch.compile(_beat), hold=torch.compile(_beat_hold))
    FAST["on"] = bool(on)


class LoopLM(nn.Module):
    """Lanes -> input cells (free links) -> one looped layer (tied links; its register is its own voltages at the end
    of the beat before) -> output cells (tied links from the looped layer). One beat a symbol, S_SUB small steps a
    beat. hold=True adds CS4's switch to every looped cell."""

    def __init__(self, V_in, K, n_in, n, seed, hold=False, a_gain=None):
        super().__init__()
        self.V_in, self.K, self.n_in, self.n, self.hold = V_in, K, n_in, n, hold
        self.cut, self.force = False, None
        g = torch.Generator().manual_seed(seed * 9973 + 11)
        rn = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
        caps = lambda w: _cap_param(torch.exp(math.log(0.002) + torch.rand(w, generator=g) * math.log(3.0)))  # noqa: E731
        P = nn.Parameter
        m = n_in + n
        self.in_gain = P(torch.zeros(()))                    # the lanes and their followers
        self.c_in = P(torch.full((V_in,), -8.0))
        self.w_leak_in = P(torch.full((V_in,), _logit(0.9)))
        self.g0_a = P(torch.full((V_in,), 12.0))
        self.g0_b = P(torch.full((V_in,), -6.0))
        self.a_up = P(_logit(0.3) + 0.5 * rn(n_in, V_in))    # the input cells
        self.a_dn = P(_logit(0.3) + 0.5 * rn(n_in, V_in))
        self.a_bias, self.a_leak = P(torch.full((n_in,), -4.0)), P(torch.full((n_in,), -4.0))
        self.a_c = P(caps(n_in))
        self.a_sharp = P(torch.zeros(n_in))
        self.c_logit_g = P(0.45 * rn(n, m))                  # the looped cells: sources are the input cells, then
        self.c_pair = P(0.8 * rn(2, n, m))                   # the register
        self.c_bias, self.c_leak = P(torch.full((n,), -4.0)), P(torch.full((n,), -4.0))
        self.c_c = P(caps(n))
        self.c_sharp = P(torch.zeros(n))
        self.o_logit_g = P(0.45 * rn(K, n))                  # the output cells
        self.o_pair = P(0.8 * rn(2, K, n))
        self.o_bias, self.o_leak = P(torch.full((K,), -4.0)), P(torch.full((K,), -4.0))
        self.o_c = P(caps(K))
        self.beta = P(torch.tensor(8.0))
        self.register_buffer("a_centre", torch.full((n_in,), 0.5))
        self.register_buffer("c_centre", torch.full((n,), 0.5))
        self.register_buffer("a_kgain", torch.tensor(float(a_gain if a_gain else c2c.GAIN_K * math.sqrt(V_in))))
        self.register_buffer("c_kgain", torch.tensor(c2c.GAIN_K * math.sqrt(m)))
        if hold:
            self.h_logit_g = P(0.45 * rn(n, m))              # the switches' control nodes: one g and one t a link
            self.h_pair = P(0.8 * rn(n, m))
            self.h_rest = P(torch.zeros(2, n))
            self.register_buffer("h_centre", torch.full((n,), 0.5))
            self.register_buffer("h_gain", torch.ones(()))

    def trained(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def start(self, Bn):
        dev = self.beta.device
        return dict(v_in=torch.zeros(Bn, self.V_in, device=dev), va=torch.full((Bn, self.n_in), 0.5, device=dev),
                    vc=torch.full((Bn, self.n), 0.5, device=dev), vo=torch.full((Bn, self.K), 0.5, device=dev))

    @staticmethod
    def _gate(v, kgain, sharp, centre):
        return torch.sigmoid(kgain * sharp.clamp(-2.0, 2.0).exp() * (v - centre))

    def _tied(self, logit_g, pair, bias, leak):
        """A tied layer's links with every source's falling gate written as one minus its rising gate: the products
        with the rising gates, (2 width, sources), and what is left over, one row for the high rail and one for the
        low, by source."""
        g, t = torch.sigmoid(logit_g) / logit_g.shape[1], torch.tanh(pair)
        W2 = torch.cat([2.0 * g * t[0], 2.0 * g * t[1]], 0)
        rest = torch.cat([g * (1.0 - t[0]), g * (1.0 - t[1])], 0)
        return W2, rest, torch.cat([torch.sigmoid(bias), torch.sigmoid(leak)])

    def forward(self, x, st, probe=None):
        """x: (B, T) symbols. Returns the logits after every beat (B, T, K) and the state after the last beat.
        probe: a dict that gets the input cells' and looped cells' voltages at the end of every beat, and the
        switches' gates and control voltages averaged over each beat's small steps."""
        Bn, T = x.shape
        S, N, n_in, n, K = S_SUB, T * S_SUB, self.n_in, self.n, self.K
        # 1. the lanes' followers, every small step of the stretch
        C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(self.c_in)
        g_in = torch.sigmoid(self.w_leak_in)
        a_in = torch.exp(-g_in * (DT_SUB / C_in))
        b_in = (1.0 - a_in) / g_in.clamp_min(1e-12) * (K_MAX * torch.sigmoid(self.in_gain))
        cur = F.one_hot(x, self.V_in).to(b_in.dtype).repeat_interleave(S, 1)
        v_in = ly.parallel_scan(a_in.expand(Bn, N, self.V_in).contiguous(), cur * b_in, st["v_in"])
        r0 = torch.sigmoid(self.g0_a * _mid(v_in) + self.g0_b)
        # 2. the input cells, every small step
        G = r0 @ torch.cat([torch.sigmoid(self.a_up), torch.sigmoid(self.a_dn)], 0).T
        up = G[..., :n_in] + torch.sigmoid(self.a_bias)
        tot = (up + G[..., n_in:] + torch.sigmoid(self.a_leak)).clamp_min(1e-12)
        log_a = -tot * (DT_SUB / _cap(self.a_c))
        va = ly.parallel_scan(torch.exp(log_a), -torch.expm1(log_a) * up / tot, st["va"])
        ra = self._gate(_mid(va), self.a_kgain, self.a_sharp, self.a_centre)
        # 3. the looped cells, beat by beat; the register is fixed for the beat
        W2, rest, bl = self._tied(self.c_logit_g, self.c_pair, self.c_bias, self.c_leak)
        base = rest[:, :n_in].sum(1) + bl
        reg_rest = rest[:, n_in:].sum(1)
        GA = (ra @ W2[:, :n_in].T + base).view(Bn, T, S, 2 * n)
        W2r = W2[:, n_in:].T.contiguous()
        kC = DT_SUB / _cap(self.c_c)
        if self.hold:
            gh, th = torch.sigmoid(self.h_logit_g) / (n_in + n), torch.tanh(self.h_pair)
            Wh, hrest, hr = 2.0 * gh * th, gh * (1.0 - th), 0.25 * torch.exp(self.h_rest)
            UA = (ra @ Wh[:, :n_in].T + hrest[:, :n_in].sum(1) + hr[0]).view(Bn, T, S, n)
            Whr, h_reg_rest = Wh[:, n_in:].T.contiguous(), hrest[:, n_in:].sum(1)
            tot_h = 2.0 * gh.sum(1) + hr[0] + hr[1]
        vc, mids, ends, ms, us = st["vc"], [], [], [], []
        GA = GA.unbind(1)                                    # one slice a beat, taken apart once: indexing the big
        if self.hold:                                        # tensor beat by beat would cost a full-size copy a beat
            UA = UA.unbind(1)                                # on the way back
        gk = self.c_kgain * self.c_sharp.clamp(-2.0, 2.0).exp()
        gc = self.c_centre
        beat, beat_hold = (FAST["beat"], FAST["hold"]) if FAST["on"] else (_beat, _beat_hold)
        for t in range(T):
            if not self.hold and not self.cut:
                vc, mid = beat(vc, GA[t], W2r, reg_rest, kC, gk, gc)
            elif self.hold and not self.cut and self.force is None:
                vc, mid, m, u = beat_hold(vc, GA[t], UA[t], W2r, reg_rest, kC, gk, gc, Whr, h_reg_rest,
                                          1.0 / tot_h, self.h_gain, self.h_centre)
            else:
                G, m, u = GA[t], None, None
                if not self.cut:
                    rr = torch.sigmoid(gk * (vc - gc))
                    G = G + (rr @ W2r + reg_rest)[:, None, :]
                if self.hold:
                    if not self.cut:
                        u = (UA[t] + (rr @ Whr + h_reg_rest)[:, None, :]) / tot_h
                    else:                                    # with the loop cut the register's links carry nothing
                        u = UA[t] / (tot_h - 2.0 * gh[:, n_in:].sum(1))
                    m = torch.sigmoid(self.h_gain * (u - self.h_centre)) if self.force is None else \
                        torch.full_like(u, float(self.force))
                vc, mid = _beat_plain(vc, G, kC, m)
            mids.append(mid)
            if probe is not None:
                ends.append(vc)
                if self.hold:
                    ms.append(m.mean(1))
                    us.append(u.mean(1))
        # 4. the output cells, every small step
        rc = self._gate(torch.stack(mids, 1).view(Bn, N, n), self.c_kgain, self.c_sharp, self.c_centre)
        W2o, resto, blo = self._tied(self.o_logit_g, self.o_pair, self.o_bias, self.o_leak)
        G = rc @ W2o.T + (resto.sum(1) + blo)
        up = G[..., :K]
        tot = (up + G[..., K:]).clamp_min(1e-12)
        log_a = -tot * (DT_SUB / _cap(self.o_c))
        vo = ly.parallel_scan(torch.exp(log_a), -torch.expm1(log_a) * up / tot, st["vo"])
        if probe is not None:
            probe.update(va=va[:, S::S], vc=torch.stack(ends, 1))
            if self.hold:
                probe.update(m=torch.stack(ms, 1), u=torch.stack(us, 1))
        new = dict(v_in=v_in[:, -1].detach(), va=va[:, -1].detach(), vc=vc.detach(), vo=vo[:, -1].detach())
        return self.beta * vo[:, S::S], new


def calibrate(net, x):
    """Starting values only, from text and no answers. Three passes: each cell's gate is centred on that cell's own
    mean voltage at the ends of beats (CS2f's lively start). Then, with every switch open, the switches' gain and
    centres are set as CS4 sets them: the gain so that the gate's setting varies by about one, and never more than
    the looped cells' own gate gain; each centre so that its switch's setting averages OPEN_ARG."""
    with torch.no_grad():
        for _ in range(CAL_PASSES):
            pr = {}
            net(x, net.start(x.shape[0]), probe=pr)
            net.a_centre.copy_(pr["va"][:, CAL_FROM:].mean((0, 1)))
            net.c_centre.copy_(pr["vc"][:, CAL_FROM:].mean((0, 1)))
        if net.hold:
            pr, net.force = {}, 1.0
            net(x, net.start(x.shape[0]), probe=pr)
            net.force = None
            u = pr["u"][:, CAL_FROM:]
            mean = u.mean((0, 1))
            spread = (u - mean).pow(2).mean().sqrt().item()
            gain = min(1.0 / max(spread, 1e-6), float(net.c_kgain))
            net.h_gain.fill_(gain)
            net.h_centre.copy_(mean - OPEN_ARG / gain)
    return net


def loop_size(hold, target=TARGET):
    """The count of looped cells whose network trains closest to `target` numbers."""
    count = lambda n: LoopLM(V, V, N_IN, n, 1, hold).trained()  # noqa: E731
    lo, hi = 64, 2048
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if count(mid) < target else (lo, mid)
    return min((lo, hi), key=lambda n: abs(count(n) - target))


def l2_width(target=TARGET):
    import scaling_check as sc
    count = lambda w: sc.L2LM(V, seed=1, dev="cpu", width=w).active_trainable_count()  # noqa: E731
    lo, hi = 16, 1024
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if count(mid) < target else (lo, mid)
    return min((lo, hi), key=lambda w: abs(count(w) - target))


# ------------------------------------------------------------------------------------ the four arms, one way in
class Arm:
    """An arm's network with one way to run it: logits and the next state from symbols and a state."""

    def __init__(self, arm, seed, dev, target=TARGET, cal=None):
        self.arm, self.dev = arm, dev
        if arm in ("TL", "TH"):
            self.net = LoopLM(V, V, N_IN, loop_size(arm == "TH", target), seed, hold=arm == "TH", a_gain=A_GAIN).to(dev)
            if cal is not None:
                calibrate(self.net, cal.to(dev))
            self.size, self.numbers = self.net.n, self.net.trained()
        elif arm == "GRU":
            torch.manual_seed(seed * 7 + 3)
            self.net = GRULM(V, matched_hidden(V, target)).to(dev)
            self.size, self.numbers = self.net.gru.hidden_size, sum(p.numel() for p in self.net.parameters())
        else:
            import scaling_check as sc
            self.sc = sc
            self.net = sc.L2LM(V, seed=seed, dev=dev, width=l2_width(target))
            self.size, self.numbers = self.net.W, self.net.active_trainable_count()
        self.pick = np.random.default_rng(seed + 555)

    def start(self, Bn):
        if self.arm in ("TL", "TH"):
            return self.net.start(Bn)
        return None if self.arm == "GRU" else self.net.start(Bn)

    def run(self, x, st, train=False):
        if self.arm in ("TL", "TH"):
            return self.net(x, st)
        if self.arm == "GRU":
            lg, h = self.net(x, st)
            return lg, h.detach()
        S = (2, 4)[int(self.pick.integers(0, 2))] if train else 4    # F2's practice for this core
        if st is None:
            st = self.net.start(x.shape[0])
        lg, st = self.net.forward_seq(x, st, S, 0.020 / S, ckpt=train)
        return lg.float(), st


# ------------------------------------------------------------------------------------ the tests
def test_text(turns):
    """The same test text for every arm and seed: TEST_B readers of TEST_CHARS characters and their replies."""
    seed = BENCH_SEED * 1000 + (0 if turns == tw.PRACTICE_TURNS else 1)
    return tw.readers(seed, TEST_B, TEST_CHARS + 1, turns, spans=True)


def right_chars(arm, ids, chunk=L):
    """For every reader and position, whether the arm's first choice for the next character is the next character;
    and the bits a character it pays. ids: (B, n + 1). Always with the beat functions as written."""
    was, FAST["on"] = FAST["on"], False
    try:
        return _right_chars(arm, ids, chunk)
    finally:
        FAST["on"] = was


def _right_chars(arm, ids, chunk):
    dev = arm.dev
    X = torch.from_numpy(ids.astype(np.int64)).to(dev)
    n = X.shape[1] - 1
    ok = torch.zeros(X.shape[0], n, dtype=torch.bool, device=dev)
    bits, st = 0.0, arm.start(X.shape[0])
    with torch.no_grad():
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            x, y = X[:, i:j], X[:, i + 1:j + 1]
            lg, st = arm.run(x, st)
            ok[:, i:j] = lg.argmax(-1) == y
            bits += float(F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), reduction="sum")) / LN2
    return ok.cpu().numpy(), bits / (X.shape[0] * n)


def replies(ok, spans):
    """One row a reply: the span's columns and, last, whether every character of the reply (its newline too) was
    the arm's first choice. Character i of the text is predicted at position i - 1."""
    rows = []
    for b, sp in enumerate(spans):
        c = np.concatenate([[0], np.cumsum(ok[b])])
        whole = (c[sp[:, 1] - 1] - c[sp[:, 0] - 1]) == (sp[:, 1] - sp[:, 0])
        rows.append(np.concatenate([sp, whole[:, None].astype(np.int64)], 1))
    return np.concatenate(rows)


def pct(rows, mask):
    return round(100.0 * float(rows[mask, -1].mean()), 2) if mask.any() else None


def score(rows):
    """Per cent of replies right, by kind of turn; for questions about things told, by thread, by the number of
    changes since the thing was first told, and by the number of turns since it was last told or changed."""
    kind, known, ask = rows[:, 3], rows[:, 4] == 1, rows[:, 3] == 2
    told = ask & known
    out = dict(told=pct(rows, told), n_told=int(told.sum()), untold=pct(rows, ask & ~known), n_untold=int((ask & ~known).sum()),
               tell=pct(rows, kind == 0), change=pct(rows, kind == 1), fill=pct(rows, kind == 3))
    out["thread"] = {tw.SKILLS[k]: pct(rows, told & (rows[:, 2] == k)) for k in range(len(tw.KINDS))}
    ch = np.minimum(rows[:, 5], 4)
    out["changes"] = {("4+" if c == 4 else str(c)): pct(rows, told & (ch == c)) for c in range(5)}
    gap = rows[:, 6]
    out["gap"] = {"1-2": pct(rows, told & (gap <= 2)), "3-5": pct(rows, told & (gap >= 3) & (gap <= 5)),
                  "6-10": pct(rows, told & (gap >= 6) & (gap <= 10)), "11+": pct(rows, told & (gap >= 11))}
    return out


def bench(arm, turns, cut=False):
    ids, spans = test_text(turns)
    if cut:
        arm.net.cut = True
    ok, bits = right_chars(arm, ids)
    if cut:
        arm.net.cut = False
    res = score(replies(ok, spans))
    res["bits"] = round(bits, 4)
    return res


def quick(arm, ids, spans):
    """A small look during practice: questions about things told, on the first eight readers' first 8,000 characters."""
    ok, bits = right_chars(arm, ids[:8, :8001])
    rows = replies(ok, [s[s[:, 1] <= 8000] for s in spans[:8]])
    return pct(rows, (rows[:, 3] == 2) & (rows[:, 4] == 1)), round(bits, 4)


def say(arm, lines, max_len=80):
    """Type the lines to the arm one after another and return its replies, each its own first choices up to the
    newline. The state runs on from line to line, as in a session."""
    dev, out = arm.dev, []
    st = arm.start(1)
    was, FAST["on"] = FAST["on"], False
    with torch.no_grad():
        for q in lines:
            ids = torch.from_numpy(tw.encode(f"Q: {q}\nA: ").astype(np.int64)).to(dev)[None]
            lg, st = arm.run(ids, st)
            nxt, reply = int(lg[0, -1].argmax()), []
            while nxt != 0 and len(reply) < max_len:         # symbol 0 is the newline
                reply.append(nxt)
                lg, st = arm.run(torch.tensor([[nxt]], device=dev), st)
                nxt = int(lg[0, -1].argmax())
            lg, st = arm.run(torch.tensor([[0]], device=dev), st)
            out.append(tw.decode(reply))
    FAST["on"] = was
    return out


SAMPLE = ["Hello.", "My dog's name is Rex.", "I have three apples.", "The ball is under the left cup.",
          "What is my dog's name?", "I swap the left cup and the right cup.", "I get two more apples.",
          "Where is the ball?", "How many apples do I have?", "No, my dog's name is Max.", "Thank you.",
          "I swap the right cup and the middle cup.", "What is my dog called?", "Which cup is the ball under?",
          "Where do I live?"]
SAMPLE_WANT = ["Hello!", "Okay, your dog's name is Rex.", "Okay, you have three apples.",
               "Okay, the ball is under the left cup.", "Your dog's name is Rex.", "Okay.", "Okay.",
               "The ball is under the right cup.", "You have five apples.", "Okay, your dog's name is Max.",
               "You are welcome.", "Okay.", "Your dog's name is Max.", "The ball is under the middle cup.",
               "I don't know."]


# ------------------------------------------------------------------------------------ practice
def net_path(arm, seed, tag=""):
    return NETS / f"{tag}{arm}_s{seed}.pt"


def practice(arm_name, seed, dev, lr0, updates=UPDATES, look=500, quiet=False, stop=None):
    """Adam, a cosine from lr0 to a tenth of it over `updates`, gradients clipped at 1, the state carried from update
    to update (never reset: a session's replies depend on all of it). stop: end after this many updates, on the
    schedule of the full run (the pilot)."""
    total, updates = updates, min(stop or updates, updates)
    X = tw.readers(seed, B, updates * L + 1)
    arm = Arm(arm_name, seed, dev, cal=torch.from_numpy(X[:CAL_B, :CAL_T].astype(np.int64)))
    opt = torch.optim.Adam([p for p in arm.net.parameters() if p.requires_grad], lr=lr0)
    ids_t, spans_t = test_text(tw.PRACTICE_TURNS)
    if not quiet:
        print(f"circuit_lang {arm_name} s{seed}: {arm.numbers:,} trained numbers, size {arm.size}; {updates:,} updates "
              f"of {B} readers x {L} characters, lr {lr0}", flush=True)
    st, log, recent, t0 = arm.start(B), [], [], time.perf_counter()
    Xd = torch.from_numpy(X.astype(np.int64))
    for u in range(updates):
        x, y = Xd[:, u * L:(u + 1) * L].to(dev), Xd[:, u * L + 1:(u + 1) * L + 1].to(dev)
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / total)))
        lg, st = arm.run(x, st, train=True)
        loss = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(arm.net.parameters(), 1.0)
        opt.step()
        recent.append(float(loss.detach()) / LN2)
        if not math.isfinite(recent[-1]):
            print("the loss is not a number: stopped", flush=True)
            break
        if (u + 1) % 100 == 0:
            row = dict(update=u + 1, bits=round(float(np.mean(recent)), 4))
            recent = []
            if (u + 1) % look == 0 or u + 1 == updates:
                row["told"], row["test_bits"] = quick(arm, ids_t, spans_t)
            log.append(row)
            if not quiet and "told" in row:
                dt = (time.perf_counter() - t0) / (u + 1)
                print(f"{time.strftime('%H:%M:%S')} {arm_name} s{seed} update {u + 1:5d}/{updates}  practice "
                      f"{row['bits']:.4f} bits  told-questions {row['told']}%  {dt:.3f} s/update", flush=True)
    return arm, log, time.perf_counter() - t0


def run(arm_name, seed, dev, lr0=None, updates=UPDATES, tag="", stop=None):
    lr0 = lr0 or LR[arm_name]
    OUT.mkdir(parents=True, exist_ok=True)
    arm, log, seconds = practice(arm_name, seed, dev, lr0, updates, stop=stop)
    res = dict(arm=arm_name, seed=seed, lr=lr0, updates=len(log) * 100, numbers=arm.numbers, size=arm.size, log=log,
               seconds=round(seconds, 1), device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    if not tag:                                              # a pilot keeps its practice log only
        res["fresh"] = bench(arm, tw.PRACTICE_TURNS)
        res["long"] = bench(arm, tw.LONG_TURNS)
        if arm_name in ("TL", "TH"):
            res["fresh_cut"] = bench(arm, tw.PRACTICE_TURNS, cut=True)
        res["sample"] = say(arm, SAMPLE)
        NETS.mkdir(parents=True, exist_ok=True)
        torch.save(arm.net.state_dict(), net_path(arm_name, seed))
    name = f"{tag}{arm_name}_s{seed}" + (f"_lr{lr0:g}" if tag else "")
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    tail = f"fresh {res['fresh']['told']}% long {res['long']['told']}% bits {res['fresh']['bits']}" if not tag else \
        f"practice bits, updates {len(log) * 100 - 99}-{len(log) * 100}: {log[-1]['bits']}"
    print(f"[{name}] {tail}", flush=True)


def pilot_table():
    """Each pilot run's practice loss over its updates 501-600, and the rate each arm's marked runs use: the one
    with the lowest. A run that stopped early does not count."""
    rows, pick = [], {}
    for a in ARMS:
        best = None
        for lr in PILOT_RATES[a] + PILOT_MORE[a]:
            p = OUT / f"pilot{a}_s{PILOT_SEED}_lr{lr:g}.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            done = r["updates"] == PILOT_STOP
            bits = r["log"][-1]["bits"] if done else float("inf")
            rows.append((a, lr, bits, r["updates"], r["seconds"]))
            if done and (best is None or bits < best[0]):
                best = (bits, lr)
        if best:
            pick[a] = best[1]
    return rows, pick


def pilot_more(jobs):
    """NOTE 1's extension: while an arm's best rate is the highest it has tried, try the next rate up, at most
    two more. Returns the rates the marked runs use."""
    for _ in range(len(PILOT_MORE["TL"])):
        rows, pick = pilot_table()
        tried = {a: [lr for b, lr, *_ in rows if b == a] for a in ARMS}
        todo = []
        for a in ARMS:
            ladder = PILOT_RATES[a] + PILOT_MORE[a]
            if a in pick and pick[a] == max(tried[a]) and ladder.index(pick[a]) + 1 < len(ladder):
                todo.append((a, PILOT_SEED, ladder[ladder.index(pick[a]) + 1], "pilot", PILOT_STOP))
        if not todo:
            break
        launch(todo, jobs)
    return pilot_table()


def launch(specs, jobs, fast_on=True):
    """Run `run` once for each (arm, seed, rate, tag, stop) in its own process, `jobs` at a time."""
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo, live, bad = list(specs), [], 0
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    while todo or live:
        while todo and len(live) < jobs:
            a, s, lr, tag, stop = todo.pop(0)
            name = f"{tag}{a}_s{s}" + (f"_lr{lr:g}" if tag else "")
            log = open(OUT / "logs" / f"{name}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_lang.py"), "run", "--arm", a, "--seed", str(s),
                   "--lr", str(lr)] + (["--tag", tag, "--stop", str(stop)] if tag else []) + \
                  (["--fast"] if fast_on and a in ("TL", "TH") else [])
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log, name))
        time.sleep(5)
        for item in list(live):
            p, log, name = item
            if p.poll() is not None:
                log.close()
                live.remove(item)
                bad += p.returncode != 0
                print(f"{time.strftime('%H:%M:%S')} ended rc={p.returncode} {name}; {len(todo)} waiting, {len(live)} "
                      f"running", flush=True)
    print(f"{time.strftime('%H:%M:%S')} all ended; {bad} with a non-zero return code", flush=True)


def load(arm_name, seed, dev):
    X = tw.readers(seed, B, CAL_T + 1)
    arm = Arm(arm_name, seed, dev, cal=torch.from_numpy(X[:CAL_B, :CAL_T].astype(np.int64)))
    arm.net.load_state_dict(torch.load(net_path(arm_name, seed), map_location=dev))
    return arm


# ------------------------------------------------------------------------------------ digest
def digest():
    res = {}
    for p in sorted(OUT.glob("*_s?.json")):
        r = json.loads(p.read_text())
        res[(r["arm"], r["seed"])] = r
    prow, ppick = pilot_table()
    lines = [f"CL1 (circuit_lang.py; {MARKS}): a language circuit with a loop, on talk_world.py's typed conversations.",
             f"TL: K3 at language size. TH: TL with a hold switch. GRU: one layer. L2: the present language core without "
             f"its notebook. Each about {TARGET:,} trained numbers; {UPDATES:,} updates of {B} readers x {L} characters.",
             f"A reply is right only if every character of it is the arm's first choice. 'told': questions about things "
             f"the session told; 'not told': questions whose right reply is \"{tw.IDK}\".",
             f"'fresh': {TEST_B} readers x {TEST_CHARS:,} characters of sessions like practice's ({tw.PRACTICE_TURNS[0]}-"
             f"{tw.PRACTICE_TURNS[1]} turns); 'long': sessions of {tw.LONG_TURNS[0]}-{tw.LONG_TURNS[1]} turns, never "
             f"practised; 'cut': fresh, with the loop cut. 'bits': bits a character on fresh.",
             ""]
    if prow:
        lines.append(f"The pilot (seed {PILOT_SEED}, not marked): practice bits a character over updates {PILOT_STOP - 99}-"
                     f"{PILOT_STOP} of the full schedule, by starting rate; '*' is the rate the arm's marked runs use")
        for a, lr, bits, upd, sec in prow:
            lines.append(f"  {a:4s} lr {lr:<6g} {bits:.4f}{' *' if ppick.get(a) == lr else '  '}  ({upd} updates, "
                         f"{sec / max(upd, 1):.3f} s/update)")
        lines.append("")
    lines.append("arm  seed    lr  numbers  size   bits | fresh: told not-told  tell change | long: told not-told |   cut "
                 "| s/update")
    for a in ARMS:
        for s in SEEDS:
            r = res.get((a, s))
            if r is None:
                continue
            f, lg = r["fresh"], r["long"]
            cut = f"{r['fresh_cut']['told']:5.1f}" if "fresh_cut" in r else "    -"
            lines.append(f"{a:4s} {s:4d} {r['lr']:5g} {r['numbers']:8,d} {r['size']:5d} {f['bits']:6.4f} | {f['told']:11.2f} "
                         f"{f['untold']:8.2f} {f['tell']:5.1f} {f['change']:6.1f} | {lg['told']:10.2f} {lg['untold']:8.2f} | "
                         f"{cut} | {r['seconds'] / max(r['updates'], 1):8.3f}")
    for title, key in (("by thread", "thread"), ("by the number of changes since the thing was first told", "changes"),
                       ("by the number of turns since it was last told or changed", "gap")):
        for name in ("fresh", "long"):
            rows = [(a, s, res[(a, s)][name][key]) for a in ARMS for s in SEEDS if (a, s) in res]
            if not rows:
                continue
            cols = list(rows[0][2])
            lines += ["", f"Questions about things told, {name}, {title} (per cent of replies right)",
                      "arm  seed " + " ".join(f"{c:>7s}" for c in cols)]
            for a, s, d in rows:
                lines.append(f"{a:4s} {s:4d} " + " ".join("      -" if d[c] is None else f"{d[c]:7.2f}" for c in cols))
    got = lambda a, name: [res[(a, s)][name]["told"] for s in SEEDS if (a, s) in res]  # noqa: E731
    word = lambda ok: "not all in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    full = lambda v, ok: None if len(v) < len(SEEDS) else all(ok(x) for x in v)  # noqa: E731
    tl, th, gru, l2 = (got(a, "fresh") for a in ARMS)            # ARMS is ("TL", "TH", "GRU", "L2")
    best = [max(a, b) for a, b in zip(th, tl)] if len(th) == len(tl) == len(SEEDS) else []
    pair = lambda u, v, ok: None if min(len(u), len(v)) < len(SEEDS) else all(ok(a, b) for a, b in zip(u, v))  # noqa: E731
    lines += ["", "MARKS (each on every one of seeds 1-3; questions about things told)",
              f"  L1  a looped circuit keeps what it is told: the better of TL and TH on fresh sessions {best} is 80% or "
              f"more: {word(full(best, lambda x: x >= 80.0))}",
              f"  L2  the loop is what does it: TH {th} and TL {tl} are each 25 points or more above L2 {l2}: "
              f"{word(None if min(len(th), len(tl), len(l2)) < len(SEEDS) else all(min(a, b) - c >= 25.0 for a, b, c in zip(th, tl, l2)))}",
              f"  L3  the hold switch helps: TH {th} is 5 points or more above TL {tl}: "
              f"{word(pair(th, tl, lambda a, b: a - b >= 5.0))}",
              f"  L4  near the GRU: TH {th} is within 10 points of the GRU {gru} or above it: "
              f"{word(pair(th, gru, lambda a, b: a >= b - 10.0))}",
              f"  L5  long sessions: TH {got('TH', 'long')} is 60% or more: {word(full(got('TH', 'long'), lambda x: x >= 60.0))}"]
    if len(gru) == len(SEEDS):
        lines.append(f"  Rule 6: the GRU is {'under 80% on a seed: the text is too hard at this size for any arm, and L1 and L5 are not a verdict on the circuit' if min(gru) < 80.0 else '80% or more on every seed: rule 6 does not apply'}.")
    still = []
    for a in ("TL", "TH"):
        for s in SEEDS:
            if (a, s) in res and len(res[(a, s)]["log"]) >= 10:
                b = [row["bits"] for row in res[(a, s)]["log"]]
                still.append((a, s, round(float(np.mean(b[-10:-5]) - np.mean(b[-5:])), 4)))
    if still:
        lines.append(f"  For the declared revision: practice bits over the 500 updates before the last 500, less the last "
                     f"500 (arm, seed, fall): {still}")
    samp = [(a, s, res[(a, s)]["sample"]) for a in ARMS for s in SEEDS if (a, s) in res and s == 1]
    if samp:
        lines += ["", "A session typed to seed 1 of each arm (the line typed; the right reply; each arm's reply)"]
        for i, (q, want) in enumerate(zip(SAMPLE, SAMPLE_WANT)):
            lines.append(f"  {q}")
            lines.append(f"      right: {want}")
            for a, s, out in samp:
                lines.append(f"      {a:5s}: {out[i]}" + ("" if out[i] == want else "    <- wrong"))
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def _from_k3(net):
    """A LoopLM holding a CS network's numbers (K3, or CS4's H3), for selftest 1."""
    import circuit_hold as ch
    NC, n_in, n = net.NC, net.widths[0], net.widths[1]
    A, C, O = net.layers[0], net.layers[1], net.Lout
    hold = isinstance(net, ch.HoldNet)
    lm = LoopLM(NC, net.K, n_in, n, 1, hold=hold)
    f = lambda t: t.detach().float().clone()  # noqa: E731
    with torch.no_grad():
        for name, val in (("in_gain", net.in_gain), ("c_in", net.c_in), ("w_leak_in", net.w_leak_in),
                          ("g0_a", net.gate_a[0][:NC]), ("g0_b", net.gate_b[0][:NC]), ("a_up", A.w_up[:, :NC]),
                          ("a_dn", A.w_dn[:, :NC]), ("a_bias", A.w_bias), ("a_leak", A.w_leak), ("a_c", A.c),
                          ("a_sharp", net.sharp[0]), ("c_logit_g", C.logit_g), ("c_pair", C.pair),
                          ("c_bias", C.base.w_bias), ("c_leak", C.base.w_leak), ("c_c", C.base.c),
                          ("c_sharp", net.sharp[1]), ("o_logit_g", O.logit_g), ("o_pair", O.pair),
                          ("o_bias", O.base.w_bias), ("o_leak", O.base.w_leak), ("o_c", O.base.c), ("beta", net.beta),
                          ("a_centre", net.centre[0]), ("c_centre", net.centre[1])):
            getattr(lm, name).copy_(f(val))
        lm.a_kgain.fill_(float(net.kgain[0]))
        lm.c_kgain.fill_(float(net.kgain[1]))
        if hold:
            lm.h_logit_g.copy_(f(net.hold.logit_g))
            lm.h_pair.copy_(f(net.hold.pair))
            lm.h_rest.copy_(f(net.hold.rest))
            lm.h_centre.copy_(f(net.hold.centre))
            lm.h_gain.fill_(float(net.hold.gain))
    return lm


def check(dev):
    ok = True

    def tell(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    import circuit_hold as ch
    import circuit_state2h as h
    torch.manual_seed(0)
    rng = np.random.default_rng(5)
    X, _, sym = cs.streams("SHELL", 6, 40, rng)
    xs = torch.from_numpy(sym)
    diffs = []
    for ref in (h.k3("SHELL", 1), ch.hold_net("SHELL", 1)):
        lm = _from_k3(ref)
        with torch.no_grad():
            z_ref = ref(torch.from_numpy(X))
            z, _ = lm(xs, lm.start(6))
            ref.cut = lm.cut = True
            zc_ref, (zc, _) = ref(torch.from_numpy(X)), lm(xs, lm.start(6))
            ref.cut = lm.cut = False
        diffs += [(z - z_ref).abs().max().item(), (zc - zc_ref).abs().max().item()]
        scale = z_ref.abs().max().item()
    tell("1. with K3's numbers the language circuit gives K3's answers on the cups game's lanes, and with CS4's H3's "
         "numbers H3's, the loop whole and the loop cut (largest difference under 0.001 of answers up to "
         f"{scale:.1f})", max(diffs) < 1e-3, f"largest differences {['%.1e' % d for d in diffs]}")
    net = LoopLM(V, V, 16, 48, 3, hold=True, a_gain=A_GAIN)
    text = tw.readers(2, 8, 97)
    xt = torch.from_numpy(text.astype(np.int64))
    calibrate(net, xt[:, :64])
    with torch.no_grad():
        z, s_end = net(xt[:, :96], net.start(8))
        z1, s1 = net(xt[:, :40], net.start(8))
        z2, s2 = net(xt[:, 40:96], s1)
        net.force = 1.0
        z_open, _ = net(xt[:, :96], net.start(8))
        net.force = None
        tl = LoopLM(V, V, 16, 48, 3, hold=False, a_gain=A_GAIN)
        tl.load_state_dict({k: v for k, v in net.state_dict().items() if not k.startswith("h_")}, strict=True)
        z_tl, _ = tl(xt[:, :96], tl.start(8))
    tell("2. a stretch read in two parts with the state carried over gives the answers of the stretch read whole; "
         "with every switch open TH is the TL with the same numbers",
         torch.allclose(torch.cat([z1, z2], 1), z, atol=2e-4) and torch.allclose(s2["vc"], s_end["vc"], atol=2e-5)
         and torch.allclose(z_open, z_tl, atol=1e-5),
         f"largest differences {(torch.cat([z1, z2], 1) - z).abs().max().item():.1e}, {(z_open - z_tl).abs().max().item():.1e}")
    pr = {}
    with torch.no_grad():
        net(xt[:, :96], net.start(8), probe=pr)
        gate_c = net._gate(pr["vc"][:, CAL_FROM:], net.c_kgain, net.c_sharp, net.c_centre).mean().item()
        arg = (net.h_gain * (pr["u"][:, CAL_FROM:] - net.h_centre))
    tell("3. after the starting pass the looped cells' gates are half open on average and the switches mostly open",
         0.35 < gate_c < 0.65 and 0.75 < pr["m"][:, CAL_FROM:].mean().item() < 0.95 and 0.5 < arg.std().item() < 1.7,
         f"mean gate {gate_c:.3f}; mean switch {pr['m'][:, CAL_FROM:].mean().item():.3f}, setting spread "
         f"{arg.std().item():.2f}, gain {float(net.h_gain):.1f} (looped cells' gate gain {float(net.c_kgain):.1f})")
    sizes = dict(TL=loop_size(False), TH=loop_size(True))
    nums = dict(TL=LoopLM(V, V, N_IN, sizes["TL"], 1).trained(), TH=LoopLM(V, V, N_IN, sizes["TH"], 1, True).trained(),
                GRU=sum(p.numel() for p in GRULM(V, matched_hidden(V, TARGET)).parameters()))
    import scaling_check as sc
    sizes["L2"] = l2_width()
    nums["L2"] = sc.L2LM(V, seed=1, dev="cpu", width=sizes["L2"]).active_trainable_count()
    sizes["GRU"] = matched_hidden(V, TARGET)
    tell(f"4. every arm trains within 1% of {TARGET:,} numbers", all(abs(v - TARGET) < 0.01 * TARGET for v in nums.values()),
         "; ".join(f"{a} {nums[a]:,} (size {sizes[a]})" for a in ARMS))
    small, fine, notes = 60_000, True, []
    for a in ARMS:
        arm = Arm(a, 1, "cpu", target=small, cal=xt[:, :64])
        st = arm.start(8)
        lg, st = arm.run(xt[:, :64], st, train=True)
        loss = F.cross_entropy(lg.reshape(-1, V), xt[:, 1:65].reshape(-1))
        loss.backward()
        gr = [p.grad for p in arm.net.parameters() if p.requires_grad]
        dead = sum(g is None or not torch.isfinite(g).all() or float(g.abs().sum()) == 0.0 for g in gr)
        fine &= lg.shape == (8, 64, V) and math.isfinite(loss.item()) and dead == 0
        notes.append(f"{a} {loss.item() / LN2:.2f} bits")
    tell("5. each arm at a small size reads text, and one update's learning signal is finite and reaches every trained "
         "tensor", fine, ", ".join(notes))
    ids, spans = tw.readers(4, 3, 6001, spans=True)
    perfect = np.ones((3, 6000), dtype=bool)
    rows = replies(perfect, spans)
    hurt = perfect.copy()
    asks = [(b, s) for b in range(3) for s in spans[b] if s[3] == 2 and s[4] == 1][:25]
    for b, s in asks:
        hurt[b, s[1] - 2] = False                            # the reply's closing newline predicted wrongly
    rows2 = replies(hurt, spans)
    n_told = int(((rows[:, 3] == 2) & (rows[:, 4] == 1)).sum())
    sc_all, sc_hurt = score(rows), score(rows2)
    tell("6. the scorer: a reader who is right on every character gets every reply; with one character wrong in each "
         "of 25 told-question replies it loses exactly those 25", sc_all["told"] == 100.0 and sc_all["untold"] == 100.0
         and abs(sc_hurt["told"] - 100.0 * (n_told - 25) / n_told) < 0.006 and sc_hurt["tell"] == 100.0,
         f"{n_told} told questions; {sc_hurt['told']}%")
    gru = Arm("GRU", 1, "cpu", target=small)
    out = say(gru, SAMPLE[:3])
    tell("7. the typed-session function returns one reply a line, and the sample session's right replies are the "
         "generator's", len(out) == 3 and all(isinstance(o, str) for o in out)
         and all(a == w for a, w in tw.reread("".join(f"Q: {q}\nA: {w}\n" for q, w in zip(SAMPLE, SAMPLE_WANT)))))
    if dev == "cuda":
        cal = torch.from_numpy(tw.readers(1, B, CAL_T + 1)[:CAL_B, :CAL_T].astype(np.int64))
        Xp = torch.from_numpy(tw.readers(1, B, L + 1).astype(np.int64)).to(dev)
        can = True
        try:
            agree = []
            for a in ("TL", "TH"):
                arm = Arm(a, 1, dev, cal=cal)
                with torch.no_grad():
                    fast(False)
                    z0, _ = arm.run(Xp[:, :L], arm.start(B))
                    fast(True)
                    z1, _ = arm.run(Xp[:, :L], arm.start(B))
                agree.append((z1 - z0).abs().max().item())
            tell("8. compiled, the two beat functions give the answers they give uncompiled (largest difference under "
                 "0.001)", max(agree) < 1e-3, f"{['%.1e' % d for d in agree]}")
        except Exception as e:  # noqa: BLE001
            can = False
            print(f"  [note] the beat functions could not be compiled here ({type(e).__name__}: {str(e)[:120]}); "
                  "runs use them uncompiled", flush=True)
        for a in ("TL", "TH", "TL compiled", "TH compiled", "GRU", "L2"):
            if a.endswith("compiled") and not can:
                continue
            fast(a.endswith("compiled"))
            name, a = a, a.split()[0]
            arm = Arm(a, 1, dev, cal=cal)
            opt = torch.optim.Adam(arm.net.parameters(), lr=1e-9)
            Xp = torch.from_numpy(tw.readers(1, B, 5 * L + 1).astype(np.int64)).to(dev)
            st = arm.start(B)
            torch.cuda.synchronize()
            for u in range(5):
                if u == 2:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                lg, st = arm.run(Xp[:, u * L:(u + 1) * L], st, train=True)
                loss = F.cross_entropy(lg.reshape(-1, V), Xp[:, u * L + 1:(u + 1) * L + 1].reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 3
            print(f"  timing {name}: {dt:.3f} s an update on {torch.cuda.get_device_name(0)} ({dt * UPDATES / 60:.0f} min for "
                  f"{UPDATES:,}), peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        fast(False)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "pilot", "pilot2", "all", "digest", "say"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--fast", action="store_true", help="compile the beat functions")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if a.fast:
        fast(True)
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    elif a.cmd == "run":
        run(a.arm, a.seed, dev, a.lr, a.updates, a.tag, a.stop)
    elif a.cmd == "pilot":
        launch([(arm, PILOT_SEED, lr, "pilot", PILOT_STOP) for arm in ("TL", "TH", "L2", "GRU")
                for lr in PILOT_RATES[arm]], a.jobs)
        rows, pick = pilot_table()
        for row in rows:
            print("  %s lr %g: %.4f bits (%d updates, %.0f s)" % row, flush=True)
        (OUT / "rates.json").write_text(json.dumps(pick))
        print(f"rates for the marked runs: {pick}", flush=True)
    elif a.cmd == "pilot2":
        rows, pick = pilot_more(a.jobs)
        for row in rows:
            print("  %s lr %g: %.4f bits (%d updates, %.0f s)" % row, flush=True)
        (OUT / "rates.json").write_text(json.dumps(pick))
        print(f"rates for the marked runs: {pick}", flush=True)
    elif a.cmd == "all":
        pick = json.loads((OUT / "rates.json").read_text())
        assert set(pick) == set(ARMS), "the pilot has not chosen a rate for every arm"
        todo = [(arm, s, pick[arm], "", None) for s in SEEDS for arm in ("GRU", "TH", "TL", "L2")
                if not (OUT / f"{arm}_s{s}.json").exists()]         # seed 1 of every arm first
        launch(todo, a.jobs)
        digest()
    elif a.cmd == "say":
        arm = load(a.arm, a.seed, dev)
        for q, r in zip(SAMPLE, say(arm, SAMPLE)):
            print(f"Q: {q}\nA: {r}")
    else:
        digest()


if __name__ == "__main__":
    main()
