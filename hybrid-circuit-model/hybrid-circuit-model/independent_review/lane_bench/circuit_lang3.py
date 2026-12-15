"""CL3 (15 December 2026): what the language core should be made of. Pass marks: pass_marks_cl3_cascade_parts.txt.

CL1 and CL2 found that the loop-less cascade (scaling_check.L2LM: lanes, four layers of free-link cells that each read
everything below them, output cells) learns the wording of talk_world.py's typed conversations about as fast as a
GRU, and that a circuit built like K3 (one looped layer between input cells and output cells) learns it far more
slowly. They also found a fault in the test: practice never put an arm back to rest, the test started from rest, and
some runs could not work from rest.

This script keeps the cascade and adds two parts to it, each alone and both together:

  C     the cascade as it is (L2LM's wiring and start, number for number).
  CH    C with memory cells: one cell in three of each of the four layers has a small capacitance and CS4's hold
        switch, a switch in series between the cell's node and all of its links, set by a control node that reads
        the same sources. The switch is shut most of the time and opens now and then, so the cell takes a new value
        at moments its control node picks out and keeps it between them, for 16 to 4,096 beats by the cell. How often
        each switch is open is held where it was built (trim); what is learned is when.
  CK    C with its third layer replaced by a looped layer of CS4's cells (tied links, hold switches; its register
        is its own voltages at the end of the beat before). It reads layers 1 and 2 and itself; layer 4 and the
        output cells read it. A cascade alone cannot keep a state whose next value depends on its present value (a
        swap of cups, a count, a switch pressed) for more steps than it has layers; a loop can.
  CKH   both.
  GRU   one layer, the same size: the yardstick.

Every arm trains about a million numbers. All take four small steps a beat (0.005 s each): K3's clock, and the one
the cascade is tested at. Practice is CL1's, with one change: every reader is now and then put back to rest and given
a new run of sessions to read from its first character (practice_text), so that working from rest is practised.
Every run is tested from rest and also carried on from the state its practice stopped in.

usage (from lane_bench/):
  python -I -B -u circuit_lang3.py check
  python -I -B -u circuit_lang3.py run --arm CKH --seed 1 --lr 0.05 [--tag pilot --stop 600] [--fast]
  python -I -B -u circuit_lang3.py pilot [--jobs 4] [--arms C,CH,GRU]   the pilot's runs, then the rates chosen
  python -I -B -u circuit_lang3.py all [--jobs 5] [--arms C,CH,GRU]     the marked runs, then the digest
  python -I -B -u circuit_lang3.py digest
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

import circuit_lang as cl  # noqa: E402
import circuit_state2c as c2c  # noqa: E402
import layered as ly  # noqa: E402
import talk_world as tw  # noqa: E402
from lang.baselines import GRULM, matched_hidden  # noqa: E402

OUT = HERE / "results" / "circuit_lang3"
NETS = cl.NETS                                               # trained networks and states, outside the repository
MARKS = "pass_marks_cl3_cascade_parts.txt"
ARMS = ("C", "CH", "CK", "CKH", "GRU")
CIRCUITS = ARMS[:4]
SEEDS = (1, 2, 3)
V = tw.V
TARGET = 1_000_000
B, L, UPDATES = 64, 256, 6000
S, DT = cl.S_SUB, cl.DT_SUB                                  # four small steps a beat
P_RESTART = 1.0 / 32                                         # a reader's chance, each update, of being put to rest
MEM_SHARE, T_LO, T_HI = 1.0 / 3.0, 16.0, 4096.0              # memory cells: their share, their holding times in beats
G_MEM = 3.0                                                  # a memory cell's switch: how far its setting swings
OPEN_ARG = cl.OPEN_ARG                                       # the looped layer's other switches' mean setting (CS4's)
SW_STEP = 0.3                                                # the switches' own numbers move this much as fast
TRIM_EVERY, TRIM_MIX = 5, 0.5                                # how often practice trims the switches, and how far
CAL_T3 = 256                                                 # characters of each reader's text that start_up reads
LOOP_PASSES = 4
PILOT_SEED, PILOT_STOP = 7, 600
PILOT_RATES = dict(C=(0.05, 0.125), CH=(0.05, 0.125), CK=(0.05, 0.125), CKH=(0.05, 0.125), GRU=(0.002, 0.005))
STEP, MAX_STEPS = 2.5, 2                                     # the pilot widens a search by this factor, this often
STATE_THREADS = ("cups", "count", "light")                   # the next state depends on the present one
LN2 = math.log(2.0)
P = nn.Parameter


# ------------------------------------------------------------------------------------ the circuit
class Cascade(nn.Module):
    """Lanes -> layer 1 -> layer 2 -> layer 3 -> layer 4 -> output cells; every layer reads everything below it.
    With hold=False and loop=False this is scaling_check.L2LM at four small steps a beat, number for number
    (selftest 1). hold: one cell in three of each free-link layer is a memory cell with a hold switch. loop: layer 3
    is a looped layer of tied-link cells, every one with a hold switch and one in three a memory cell, reading
    layers 1 and 2 and its own register."""

    def __init__(self, V_, width, seed, dev, hold=False, loop=False):
        super().__init__()
        self.V, self.W, self.hold, self.loop = V_, width, hold, loop
        self.cut, self.force = False, {}
        W = width
        torch.manual_seed(seed)
        f64 = dict(dtype=torch.float64, device=dev)
        self.in_gain = P(torch.zeros((), **f64))
        self.beta = P(torch.tensor(8.0, **f64))
        self.in_c = P(torch.full((V_,), -8.0, **f64))
        self.in_leak = P(torch.full((V_,), math.log(0.9 / 0.1), **f64))
        mk = lambda d_in, w, k: ly.ConductanceLayer(d_in, w, 2, seed * 100 + k, dev, rise_only_first=V_,  # noqa: E731
                                                    log_cap=True)
        self.L1 = mk(V_, W, 1)
        self.L2 = mk(V_ + W, W, 2)
        if not loop:
            self.L3 = mk(V_ + 2 * W, W, 3)
        self.L4 = mk(V_ + 3 * W, W, 4)
        self.Lout = mk(V_ + 4 * W, V_, 5)
        g = torch.Generator(device=dev).manual_seed(seed * 100 + 9)      # the gates, drawn as L2LM draws them
        self.banks = nn.ModuleList()
        for idx, sz in enumerate((V_, W, W, W, W)):
            if idx == 0:
                a_p, b_p = torch.full((sz,), 12.0, **f64), torch.full((sz,), -6.0, **f64)
                a_n, b_n = torch.full((sz,), -12.0, **f64), torch.full((sz,), 6.0, **f64)
            else:
                r1, r2, r3, r4 = (torch.rand(sz, generator=g, device=dev, dtype=torch.float64) for _ in range(4))
                a_p = 6.0 + 6.0 * r1
                b_p = -a_p * (0.45 + 0.33 * r2)
                a_n = -(6.0 + 6.0 * r3)
                b_n = -a_n * (0.22 + 0.33 * r4)
            mod = nn.Module()
            mod.a, mod.b = P(torch.cat([a_p, a_n])), P(torch.cat([b_p, b_n]))
            self.banks.append(mod)
        h = torch.Generator().manual_seed(seed * 9973 + 11)
        rn = lambda *s: torch.randn(*s, generator=h).to(dev)  # noqa: E731
        if loop:                                             # the looped layer: CS4's cell, as circuit_lang.LoopLM
            m = 3 * W                                        # sources: layers 1 and 2, then its own register
            caps = torch.exp(math.log(0.002) + torch.rand(W, generator=h) * math.log(3.0))
            self.k_logit_g = P(0.45 * rn(W, m))
            self.k_pair = P(0.8 * rn(2, W, m))
            self.k_bias, self.k_leak = P(torch.full((W,), -4.0, device=dev)), P(torch.full((W,), -4.0, device=dev))
            self.k_c = P(cl._cap_param(caps).to(dev))
            self.k_sharp = P(torch.zeros(W, device=dev))
            self.s_logit_g = P(0.45 * rn(W, m))              # its switches' control nodes
            self.s_pair = P(0.8 * rn(W, m))
            self.s_rest = P(torch.zeros(2, W, device=dev))
            self.register_buffer("k_centre", torch.full((W,), 0.5, device=dev))
            self.register_buffer("k_kgain", torch.tensor(c2c.GAIN_K * math.sqrt(m), device=dev))
            self.register_buffer("s_centre", torch.full((W,), 0.5, device=dev))
            self.register_buffer("s_gain", torch.ones(W, device=dev))
            self.register_buffer("s_want", torch.full((W,), 0.5, device=dev))
            self.register_buffer("s_mem", torch.zeros(W, dtype=torch.bool, device=dev))
            self.s_mem[torch.randperm(W, generator=h)[:self.n_mem()]] = True
        self.switched = tuple(k for k in (1, 2, 3, 4) if hold and not (loop and k == 3))
        for k in self.switched:                              # the free-link layers' memory cells: a control node each
            d_in, nm = V_ + (k - 1) * W, self.n_mem()
            self.register_buffer(f"mem{k}", torch.randperm(W, generator=h)[:nm].sort().values.to(dev))
            setattr(self, f"sw_logit_g{k}", P(0.45 * rn(nm, d_in)))
            setattr(self, f"sw_pair{k}", P(0.8 * rn(nm, d_in)))
            setattr(self, f"sw_rest{k}", P(torch.zeros(2, nm, device=dev)))
            self.register_buffer(f"sw_centre{k}", torch.full((nm,), 0.5, device=dev))
            self.register_buffer(f"sw_gain{k}", torch.ones(nm, device=dev))
            self.register_buffer(f"sw_want{k}", torch.full((nm,), 0.5, device=dev))

    def n_mem(self):
        return max(1, round(self.W * MEM_SHARE))

    def layers(self):
        return [self.L1, self.L2] + ([] if self.loop else [self.L3]) + [self.L4, self.Lout]

    def live(self):
        """The numbers that are trained. With a looped layer the third layer's own gates are not used."""
        skip = {id(p) for p in self.banks[3].parameters()} if self.loop else set()
        return [p for p in self.parameters() if id(p) not in skip]

    def trained(self):
        """Counted as scaling_check.L2LM counts: links that the masks leave out are not numbers."""
        tot = 2 + 2 * self.V
        for lay in self.layers():
            tot += 2 * int(lay.mask.sum().item()) + 3 * lay.width
        tot += 2 * self.V + 4 * self.W * (3 if self.loop else 4)
        tot += sum(p.numel() for name, p in self.named_parameters() if name[:2] in ("k_", "s_", "sw"))
        return tot

    def start(self, Bn):
        dev = self.in_gain.device
        f = lambda w, val: torch.full((Bn, w), val, dtype=torch.float32, device=dev)  # noqa: E731
        return dict(v_in=f(self.V, 0.0), v1=f(self.W, 0.5), v2=f(self.W, 0.5), v3=f(self.W, 0.5), v4=f(self.W, 0.5),
                    vo=f(self.V, 0.5))

    def _bank(self, v_all, i):
        """A layer's cells as the layers above read them: a rising and a falling gate each, at the middle of every
        small step."""
        v_mid = 0.5 * (v_all[:, :-1] + v_all[:, 1:])
        bk, d = self.banks[i], v_all.shape[-1]
        a, b = bk.a.to(v_mid.dtype), bk.b.to(v_mid.dtype)
        return torch.sigmoid(v_mid * a[:d] + b[:d]), torch.sigmoid(v_mid * a[d:] + b[d:])

    def _switch(self, k, ps, probe):
        """The switches of layer k's memory cells. ps: the rising gates of everything the layer reads, one tensor a
        source layer, (B, N, cells). The control node is a divider between the rails through tied links, as in CS4;
        the switch's gate is m, (B, N, memory cells)."""
        lg, pr, rs = getattr(self, f"sw_logit_g{k}"), getattr(self, f"sw_pair{k}"), getattr(self, f"sw_rest{k}")
        gh, th, hr = torch.sigmoid(lg) / lg.shape[1], torch.tanh(pr), 0.25 * torch.exp(rs)
        Wh, num, off = 2.0 * gh * th, None, 0
        for p_ in ps:
            w = p_.shape[-1]
            part = p_ @ Wh[:, off:off + w].T
            num, off = part if num is None else num + part, off + w
        u = (num + ((gh * (1.0 - th)).sum(1) + hr[0])) / (2.0 * gh.sum(1) + hr[0] + hr[1])
        if probe is not None:
            probe[f"u{k}"] = u
        if k in self.force:
            return torch.full_like(u, float(self.force[k]))
        return torch.sigmoid(getattr(self, f"sw_gain{k}") * (u - getattr(self, f"sw_centre{k}")))

    def _layer(self, k, lay, gates, v0, probe):
        """A free-link layer over the whole stretch: layered.ConductanceLayer.forward_scan with its one product
        worked source layer by source layer, so that each source layer's gates are made once and read by every layer
        above it (the lanes' falling gates have no links and are left out); and a memory cell's switch multiplying
        how fast that cell moves. gates: a (rising, falling) pair a source layer, lanes first."""
        Wm, g_bias, g_leak, C = lay.physical(torch.float32)
        d_in, G, off = lay.d_in, None, 0
        for p_, n_ in gates:
            w = p_.shape[-1]
            part = p_ @ Wm[:, off:off + w].T
            if off >= self.V:
                part = part + n_ @ Wm[:, d_in + off:d_in + off + w].T
            G, off = part if G is None else G + part, off + w
        up = G[..., :lay.width] + g_bias
        dn = G[..., lay.width:] + g_leak
        tot = (up + dn).clamp_min(ly._TINY)
        log_a = -tot * (DT / C)
        if k in self.switched:
            idx = getattr(self, f"mem{k}")
            m = self._switch(k, [g[0] for g in gates], probe)
            log_a = log_a.index_copy(2, idx, log_a.index_select(2, idx) * m)
            if probe is not None:
                probe[f"m{k}"], probe[f"tot{k}"] = m, tot.index_select(2, idx)
        a = torch.exp(log_a)
        b = (-torch.expm1(log_a)) * (up * ly.V_S) / tot
        return ly.parallel_scan(a, b, v0)

    def _loop(self, ra, vc, probe):
        """The looped layer, beat by beat (circuit_lang.LoopLM's third stage). ra: the rising gates of layers 1 and
        2 at every small step, (B, N, 2W); a tied link reads a source's falling gate as one minus its rising gate.
        Returns the cells' voltages midway through every small step and their voltages after the last beat."""
        Bn, N, ns = ra.shape
        T, n = N // S, self.W
        g, t = torch.sigmoid(self.k_logit_g) / self.k_logit_g.shape[1], torch.tanh(self.k_pair)
        W2 = torch.cat([2.0 * g * t[0], 2.0 * g * t[1]], 0)
        rest = torch.cat([g * (1.0 - t[0]), g * (1.0 - t[1])], 0)
        base = rest[:, :ns].sum(1) + torch.cat([torch.sigmoid(self.k_bias), torch.sigmoid(self.k_leak)])
        reg_rest = rest[:, ns:].sum(1)
        GA = (ra @ W2[:, :ns].T + base).view(Bn, T, S, 2 * n).unbind(1)
        W2r = W2[:, ns:].T.contiguous()
        kC = DT / cl._cap(self.k_c)
        gh, th = torch.sigmoid(self.s_logit_g) / self.s_logit_g.shape[1], torch.tanh(self.s_pair)
        Wh, hrest, hr = 2.0 * gh * th, gh * (1.0 - th), 0.25 * torch.exp(self.s_rest)
        UA = (ra @ Wh[:, :ns].T + (hrest[:, :ns].sum(1) + hr[0])).view(Bn, T, S, n).unbind(1)
        Whr, h_reg_rest = Wh[:, ns:].T.contiguous(), hrest[:, ns:].sum(1)
        tot_h = 2.0 * gh.sum(1) + hr[0] + hr[1]
        gk, gc = self.k_kgain * self.k_sharp.clamp(-2.0, 2.0).exp(), self.k_centre
        force = self.force.get(3)
        beat_hold = cl.FAST["hold"] if cl.FAST["on"] else cl._beat_hold
        mids, ends, ms, us = [], [], [], []
        for i in range(T):
            if not self.cut and force is None:
                vc, mid, m, u = beat_hold(vc, GA[i], UA[i], W2r, reg_rest, kC, gk, gc, Whr, h_reg_rest, 1.0 / tot_h,
                                          self.s_gain, self.s_centre)
            else:
                G = GA[i]
                if not self.cut:
                    rr = torch.sigmoid(gk * (vc - gc))
                    G = G + (rr @ W2r + reg_rest)[:, None, :]
                    u = (UA[i] + (rr @ Whr + h_reg_rest)[:, None, :]) / tot_h
                else:                                        # with the loop cut the register's links carry nothing
                    u = UA[i] / (tot_h - 2.0 * gh[:, ns:].sum(1))
                m = torch.sigmoid(self.s_gain * (u - self.s_centre)) if force is None else \
                    torch.full_like(u, float(force))
                vc, mid = cl._beat_plain(vc, G, kC, m)
            mids.append(mid)
            if probe is not None:
                ends.append(vc)
                ms.append(m.mean(1))
                us.append(u.mean(1))
        if probe is not None:
            probe.update(vk=torch.stack(ends, 1), mk=torch.stack(ms, 1), uk=torch.stack(us, 1))
        return torch.stack(mids, 1).view(Bn, N, n), vc

    def forward(self, x, st, probe=None):
        """x: (B, T) symbols. Returns the logits after every beat (B, T, V) and the state after the last beat."""
        Bn, T = x.shape
        N, V_, dt = T * S, self.V, torch.float32
        cur = (F.one_hot(x, V_).to(dt) * (ly.K_MAX * torch.sigmoid(self.in_gain)).to(dt)).repeat_interleave(S, dim=1)
        g_in = torch.sigmoid(self.in_leak.to(dt))
        C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(self.in_c.to(dt))
        e_in = torch.exp(-(g_in / C_in) * DT)
        v_in = ly.parallel_scan(e_in.view(1, 1, V_).expand(Bn, N, V_).contiguous(),
                                (1.0 - e_in).view(1, 1, V_) * (cur / g_in.clamp_min(1e-12)), st["v_in"])
        g0 = self._bank(v_in, 0)
        v1 = self._layer(1, self.L1, [g0], st["v1"], probe)
        g1 = self._bank(v1, 1)
        v2 = self._layer(2, self.L2, [g0, g1], st["v2"], probe)
        g2 = self._bank(v2, 2)
        if self.loop:
            mid3, v3_end = self._loop(torch.cat([g1[0], g2[0]], dim=-1), st["v3"], probe)
            p3 = torch.sigmoid(self.k_kgain * self.k_sharp.clamp(-2.0, 2.0).exp() * (mid3 - self.k_centre))
            g3 = (p3, 1.0 - p3)                              # the looped cells, read through their own sharp gate
        else:
            v3 = self._layer(3, self.L3, [g0, g1, g2], st["v3"], probe)
            g3, v3_end = self._bank(v3, 3), v3[:, -1]
        v4 = self._layer(4, self.L4, [g0, g1, g2, g3], st["v4"], probe)
        g4 = self._bank(v4, 4)
        vo = self._layer(5, self.Lout, [g0, g1, g2, g3, g4], st["vo"], probe)
        new = dict(v_in=v_in[:, -1].detach(), v1=v1[:, -1].detach(), v2=v2[:, -1].detach(), v3=v3_end.detach(),
                   v4=v4[:, -1].detach(), vo=vo[:, -1].detach())
        return self.beta.to(dt) * vo[:, S::S], new


# ------------------------------------------------------------------------------------ the start and the trim
def centres(u, gain, want):
    """The centre at which each switch's gate, averaged over the control voltages measured (u: samples x cells),
    is `want`. Found by halving."""
    lo, hi = u.min(0).values - 20.0 / gain, u.max(0).values + 20.0 / gain
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        over = torch.sigmoid(gain * (u - mid)).mean(0) > want
        lo, hi = torch.where(over, mid, lo), torch.where(over, hi, mid)
    return 0.5 * (lo + hi)


def _small_caps(n, g, dev):
    return torch.exp(math.log(0.002) + torch.rand(n, generator=g) * math.log(3.0)).to(dev)


def _taus(n, g, dev):
    return torch.exp(math.log(T_LO) + torch.rand(n, generator=g) * math.log(T_HI / T_LO)).to(dev)


def start_up(net, x, seed):
    """Starting values only, from text and no answers, layer by layer from the bottom.
    A memory cell gets a small capacitance (K3's range), so that it takes a new value within a beat when its switch
    opens, and a holding time tau, spread evenly on a log scale from T_LO to T_HI beats. With the layer's switches
    held open, the control nodes' voltages are measured over the text; the switch's gain is G_MEM over their spread
    (never more than K3's gate gain for that many sources), so that it is shut most of the time and opens now and
    then; and its centre is the one at which its gate averages 1 / (tau kappa), where the cell moves by
    exp(-kappa) in a beat with its switch open: left to itself the cell then keeps 1/e of its charge for tau beats.
    The looped layer first has its own gates centred on its cells' mean voltages (three passes, CL1's way). Its
    cells that are not memory cells get CS4's start: a gain of one over the spread and a mean setting of OPEN_ARG.
    Because its register answers to its switches, its control voltages are then measured again with the switches as
    set, LOOP_PASSES times."""
    info = {}
    with torch.no_grad():
        Bn, skip = x.shape[0], cl.CAL_FROM
        g = torch.Generator().manual_seed(seed * 131 + 7)
        for k in (1, 2, 3, 4):
            if k == 3 and net.loop:
                net.force[3] = 1.0
                for _ in range(cl.CAL_PASSES):
                    pr = {}
                    net(x, net.start(Bn), probe=pr)
                    net.k_centre.copy_(pr["vk"][:, skip:].mean((0, 1)))
                pr = {}
                net(x, net.start(Bn), probe=pr)
                u = pr["uk"][:, skip:].reshape(-1, net.W)
                m_src = net.k_logit_g.shape[1]
                tot = 2.0 * (torch.sigmoid(net.k_logit_g) / m_src).sum(1) + torch.sigmoid(net.k_bias) + \
                    torch.sigmoid(net.k_leak)
                kappa = tot * (S * DT) / cl._cap(net.k_c)
                base = 1.0 / max((u - u.mean(0)).pow(2).mean().sqrt().item(), 1e-6)
                cap, mem = float(net.k_kgain), net.s_mem
                net.s_want.copy_((1.0 / (_taus(net.W, g, u.device) * kappa)).clamp(1e-5, 0.98))
                net.s_gain.copy_(torch.where(mem, torch.full_like(kappa, min(G_MEM * base, cap)),
                                             torch.full_like(kappa, min(base, cap))))
                del net.force[3]
                for i in range(LOOP_PASSES + 1):
                    net.s_centre.copy_(torch.where(mem, centres(u, net.s_gain, net.s_want),
                                                   u.mean(0) - OPEN_ARG / net.s_gain))
                    if i < LOOP_PASSES:
                        pr = {}
                        net(x, net.start(Bn), probe=pr)
                        u = pr["uk"][:, skip:].reshape(-1, net.W)
                info[3] = dict(kappa=kappa[mem])
            elif k in net.switched:
                lay, idx = getattr(net, f"L{k}"), getattr(net, f"mem{k}")
                frac = (torch.log(_small_caps(idx.numel(), g, idx.device) / lay.cap_lo) / lay.log_span).clamp(1e-4, 1.0 - 1e-4)
                lay.c.data[idx] = torch.log(frac / (1.0 - frac)).to(lay.c.dtype)      # C = cap_lo exp(sigmoid(c) log_span)
                net.force[k] = 1.0
                pr = {}
                net(x, net.start(Bn), probe=pr)
                del net.force[k]
                u = pr[f"u{k}"][:, skip * S:].reshape(-1, idx.numel())
                kappa = pr[f"tot{k}"][:, skip * S:].mean((0, 1)) * (S * DT) / lay.physical(torch.float32)[3][idx]
                base = 1.0 / max((u - u.mean(0)).pow(2).mean().sqrt().item(), 1e-6)
                gain = torch.full_like(kappa, min(G_MEM * base, c2c.GAIN_K * math.sqrt(lay.d_in)))
                want = (1.0 / (_taus(idx.numel(), g, idx.device) * kappa)).clamp(1e-5, 0.98)
                getattr(net, f"sw_gain{k}").copy_(gain)
                getattr(net, f"sw_want{k}").copy_(want)
                getattr(net, f"sw_centre{k}").copy_(centres(u, gain, want))
                info[k] = dict(kappa=kappa)
    net.info = info
    return net


def trim(net, x, st, mix=None):
    """Hold every switch's share of time open where it was built. Practice moves the control nodes' links, and a
    small move shifts a gate that has a high gain a long way: left alone, switches end up open for good or shut for
    good, and a cell shut for good is lost. So every TRIM_EVERY updates the control voltages are measured on the
    stretch of text about to be read, and each centre is moved TRIM_MIX of the way to where the switch's gate
    averages what start_up gave it (the looped layer's other switches: to where their mean setting is OPEN_ARG).
    What practice is left to learn is when a switch opens, not how often."""
    mix = TRIM_MIX if mix is None else mix
    with torch.no_grad():
        pr = {}
        net(x, st, probe=pr)
        for k in net.switched:
            u = pr[f"u{k}"]
            new = centres(u.reshape(-1, u.shape[-1]), getattr(net, f"sw_gain{k}"), getattr(net, f"sw_want{k}"))
            getattr(net, f"sw_centre{k}").lerp_(new, mix)
        if net.loop:
            u = pr["uk"].reshape(-1, net.W)
            new = torch.where(net.s_mem, centres(u, net.s_gain, net.s_want), u.mean(0) - OPEN_ARG / net.s_gain)
            net.s_centre.lerp_(new, mix)


def look(net, x):
    """Where the switches stand on a stretch of text, by layer. Memory cells: the median of their gate's average
    over what it was built to average; the share of small steps their switch is more than half open; and the 10th,
    50th and 90th per cent points of their holding times in beats, 1 / (mean gate x kappa), with kappa as start_up
    measured it. The looped layer's other cells: their mean gate."""
    out = {}
    if not (net.switched or net.loop) or not getattr(net, "info", None):
        return out
    with torch.no_grad():
        pr = {}
        net(x, net.start(x.shape[0]), probe=pr)
        for k, inf in net.info.items():
            if k == 3 and net.loop:
                m_all = pr["mk"].reshape(-1, net.W)
                m, want = m_all[:, net.s_mem], net.s_want[net.s_mem]
            else:
                m, want = pr[f"m{k}"].reshape(-1, pr[f"m{k}"].shape[-1]), getattr(net, f"sw_want{k}")
            mean = m.mean(0)
            hold_t = (1.0 / (mean * inf["kappa"]).clamp_min(1e-6)).cpu().numpy()
            out[str(k)] = dict(gate_over_built=round(float((mean / want).median()), 3),
                               more_than_half_open=round(float((m > 0.5).float().mean()), 5),
                               hold_10_50_90=[round(float(q), 1) for q in np.percentile(hold_t, (10, 50, 90))])
            if k == 3 and net.loop:
                out["3"]["others_mean_gate"] = round(float(m_all[:, ~net.s_mem].mean()), 3)
    return out


def width_for(name, target=None):
    """The width at which the arm trains closest to `target` numbers."""
    target = target or TARGET
    count = lambda w: Cascade(V, w, 1, "cpu", hold="H" in name, loop="K" in name).trained()  # noqa: E731
    lo, hi = 8, 512
    while hi - lo > 1:
        md = (lo + hi) // 2
        lo, hi = (md, hi) if count(md) < target else (lo, md)
    return min((lo, hi), key=lambda w: abs(count(w) - target))


# ------------------------------------------------------------------------------------ the arms, one way in
class Arm:
    def __init__(self, name, seed, dev, target=None, cal=None):
        self.name = self.arm = name
        self.dev = dev
        target = target or TARGET
        if name == "GRU":
            torch.manual_seed(seed * 7 + 3)
            self.net = GRULM(V, matched_hidden(V, target)).to(dev)
            self.size, self.numbers = self.net.gru.hidden_size, sum(p.numel() for p in self.net.parameters())
            self.live = list(self.net.parameters())
        else:
            self.net = Cascade(V, width_for(name, target), seed, dev, hold="H" in name, loop="K" in name)
            if cal is not None:
                start_up(self.net, cal.to(dev), seed)
            self.size, self.numbers = self.net.W, self.net.trained()
            self.live = self.net.live()
        self.trims = name != "GRU" and bool(self.net.switched or self.net.loop)

    def start(self, Bn):
        return None if self.name == "GRU" else self.net.start(Bn)

    def run(self, x, st, train=False):
        if self.name == "GRU":
            lg, h = self.net(x, st)
            return lg, h.detach()
        return self.net(x, self.net.start(x.shape[0]) if st is None else st)

    def groups(self, lr0):
        """The trained numbers in two groups for Adam: the switches' control nodes, which a small change moves a
        long way (their gates have a high gain), take steps SW_STEP as large as the rest."""
        sw = [] if self.name == "GRU" else [p for n, p in self.net.named_parameters() if n.startswith(("sw_", "s_"))]
        ids = {id(p) for p in sw}
        out = [dict(params=[p for p in self.live if id(p) not in ids], lr=lr0, scale=1.0)]
        return out + ([dict(params=sw, lr=lr0 * SW_STEP, scale=SW_STEP)] if sw else [])

    def rest(self, st, pick):
        """The state with the picked readers put back to rest. pick: (B,) of True and False."""
        if st is None or not bool(pick.any()):
            return st
        if self.name == "GRU":
            h = st.clone()
            h[:, pick] = 0.0
            return h
        fresh = self.net.start(pick.shape[0])
        return {k: torch.where(pick[:, None], fresh[k], v) for k, v in st.items()}


# ------------------------------------------------------------------------------------ practice
def practice_text(seed, updates):
    """The practice text with restarts. X and Y, (B, updates * L): what each reader reads and the character that
    follows each. R, (updates, B): True where a reader is put to rest before that update. A reader's text is a run
    of pieces; each piece is its own talk_world reader, read from its first character (the start of a session), and
    lasts a whole number of updates drawn with chance P_RESTART of ending after each."""
    rng = np.random.default_rng(seed * 7919 + 13)
    X = np.zeros((B, updates * L), dtype=np.uint8)
    Y = np.zeros((B, updates * L), dtype=np.uint8)
    R = np.zeros((updates, B), dtype=bool)
    for b in range(B):
        u, j = 0, 0
        while u < updates:
            n = min(int(rng.geometric(P_RESTART)), updates - u)
            piece = tw.reader(10 ** 12 + seed * 10 ** 9 + b * 10 ** 6 + j, n * L + 1)
            X[b, u * L:(u + n) * L], Y[b, u * L:(u + n) * L] = piece[:-1], piece[1:]
            R[u, b] = u > 0
            u, j = u + n, j + 1
    return X, Y, R


def practice(name, seed, dev, lr0, updates=None, look_every=500, stop=None, quiet=False):
    """CL1's practice (Adam, a cosine from lr0 to a tenth of it, gradients clipped at 1, the state carried from
    update to update) on the text with restarts. Returns the arm, the log, the seconds and the last state."""
    total = updates or UPDATES
    updates = min(stop or total, total)
    X, Y, R = practice_text(seed, updates)
    arm = Arm(name, seed, dev, cal=torch.from_numpy(X[:cl.CAL_B, :CAL_T3].astype(np.int64)))
    opt = torch.optim.Adam(arm.groups(lr0))
    ids_t, spans_t = cl.test_text(tw.PRACTICE_TURNS)
    if not quiet:
        print(f"circuit_lang3 {name} s{seed}: {arm.numbers:,} trained numbers, size {arm.size}; {updates:,} updates of "
              f"{B} readers x {L} characters, lr {lr0}", flush=True)
    st, log, recent, t0 = arm.start(B), [], [], time.perf_counter()
    Xd, Yd, Rd = torch.from_numpy(X.astype(np.int64)), torch.from_numpy(Y.astype(np.int64)), torch.from_numpy(R)
    for u in range(updates):
        x, y = Xd[:, u * L:(u + 1) * L].to(dev), Yd[:, u * L:(u + 1) * L].to(dev)
        st = arm.rest(st, Rd[u].to(dev))
        if arm.trims and u % TRIM_EVERY == 0:
            trim(arm.net, x, st)
        for gr in opt.param_groups:
            gr["lr"] = lr0 * gr["scale"] * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / total)))
        lg, st = arm.run(x, st, train=True)
        loss = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(arm.live, 1.0)
        opt.step()
        recent.append(float(loss.detach()) / LN2)
        if not math.isfinite(recent[-1]):
            print("the loss is not a number: stopped", flush=True)
            break
        if (u + 1) % 100 == 0:
            row = dict(update=u + 1, bits=round(float(np.mean(recent)), 4))
            recent = []
            if (u + 1) % look_every == 0 or u + 1 == updates:
                row["told"], row["test_bits"] = cl.quick(arm, ids_t, spans_t)
            log.append(row)
            if not quiet and "told" in row:
                dt = (time.perf_counter() - t0) / (u + 1)
                print(f"{time.strftime('%H:%M:%S')} {name} s{seed} update {u + 1:5d}/{updates}  practice "
                      f"{row['bits']:.4f} bits  told-questions {row['told']}%  {dt:.3f} s/update", flush=True)
    return arm, log, time.perf_counter() - t0, st


def bench_from(arm, turns, st):
    """cl.bench with every reader starting from the state `st` (one row a reader) in place of rest."""
    keep = arm.start
    arm.start = lambda Bn: st                                # cl._right_chars asks the arm for its starting state
    try:
        return cl.bench(arm, turns)
    finally:
        arm.start = keep


def state_threads(res):
    """The mean, over the threads whose next state depends on the present one, of questions about things told."""
    return round(float(np.mean([res["thread"][k] for k in STATE_THREADS])), 2)


def net_path(name, seed):
    return NETS / f"cl3_{name}_s{seed}.pt"


def run(name, seed, dev, lr0, tag="", stop=None):
    OUT.mkdir(parents=True, exist_ok=True)
    arm, log, seconds, st = practice(name, seed, dev, lr0, stop=stop)
    res = dict(arm=name, seed=seed, lr=lr0, updates=len(log) * 100, numbers=arm.numbers, size=arm.size, log=log,
               seconds=round(seconds, 1), device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    if not tag:                                              # a pilot keeps its practice log only
        assert cl.TEST_B == B
        res["fresh"] = cl.bench(arm, tw.PRACTICE_TURNS)
        res["long"] = cl.bench(arm, tw.LONG_TURNS)
        res["fresh_on"] = bench_from(arm, tw.PRACTICE_TURNS, st)       # carried on from where practice stopped
        res["long_on"] = bench_from(arm, tw.LONG_TURNS, st)
        if "K" in name:
            res["fresh_cut"] = cl.bench(arm, tw.PRACTICE_TURNS, cut=True)
        res["sample"] = cl.say(arm, cl.SAMPLE)
        if name != "GRU":
            text = torch.from_numpy(tw.readers(seed, 16, 513)[:, :512].astype(np.int64)).to(dev)
            was, cl.FAST["on"] = cl.FAST["on"], False
            res["look_end"] = look(arm.net, text)
            cl.FAST["on"] = was
            res["beta"] = round(float(arm.net.beta.detach()), 3)
        NETS.mkdir(parents=True, exist_ok=True)
        torch.save(arm.net.state_dict(), net_path(name, seed))
        torch.save(st, NETS / f"cl3_{name}_s{seed}_state.pt")
    fname = f"{tag}{name}_s{seed}" + (f"_lr{lr0:g}" if tag else "")
    (OUT / f"{fname}.json").write_text(json.dumps(res, indent=1))
    tail = (f"from rest: told {res['fresh']['told']}% long {res['long']['told']}% bits {res['fresh']['bits']}; carried "
            f"on: told {res['fresh_on']['told']}% long {res['long_on']['told']}% bits {res['fresh_on']['bits']}") \
        if not tag else f"practice bits, updates {len(log) * 100 - 99}-{len(log) * 100}: {log[-1]['bits']}"
    print(f"[{fname}] {tail}", flush=True)


# ------------------------------------------------------------------------------------ the pilot and the launcher
def pilot_rows():
    rows = []
    for p in sorted(OUT.glob(f"pilot*_s{PILOT_SEED}_lr*.json")):
        r = json.loads(p.read_text())
        if r["updates"] >= PILOT_STOP and r["log"]:
            rows.append((r["arm"], r["lr"], r["log"][-1]["bits"], r["updates"], r["seconds"]))
        else:                                                # a run the loss stopped: it counts as the worst
            rows.append((r["arm"], r["lr"], float("inf"), r["updates"], r["seconds"]))
    return sorted(rows)


def best(rows, arm):
    mine = [(bits, lr) for a, lr, bits, *_ in rows if a == arm]
    return min(mine) if mine else None


def wider(rows, arm):
    """The next rate to try for an arm, or None: one step past its better rate if that is the highest or the lowest
    it has tried, and it has not yet been widened MAX_STEPS times that way."""
    tried = sorted(lr for a, lr, *_ in rows if a == arm)
    if not tried:
        return None
    lr = best(rows, arm)[1]
    base = PILOT_RATES[arm]
    if lr == tried[-1] and sum(t > max(base) * 1.0001 for t in tried) < MAX_STEPS:
        return round(lr * STEP, 6)
    if lr == tried[0] and sum(t < min(base) * 0.9999 for t in tried) < MAX_STEPS:
        return round(lr / STEP, 6)
    return None


def launch(specs, jobs):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo, live, bad = list(specs), [], 0
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    while todo or live:
        while todo and len(live) < jobs:
            a, s, lr, tag, stop = todo.pop(0)
            name = f"{tag}{a}_s{s}" + (f"_lr{lr:g}" if tag else "")
            log = open(OUT / "logs" / f"{name}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_lang3.py"), "run", "--arm", a, "--seed", str(s),
                   "--lr", str(lr), "--fast"] + (["--tag", tag, "--stop", str(stop)] if tag else [])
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


def pilot(jobs, arms=ARMS):
    """Every arm at its two starting rates; then, as long as an arm's better rate is at the edge of what it has
    tried, one more rate past that edge, at most MAX_STEPS times each way. The same rule for every arm. `arms`: the
    arms to do now (pass marks, NOTE 2: the arms are run in two groups); the rates already chosen for others stay."""
    Pl = lambda a, lr: (a, PILOT_SEED, lr, "pilot", PILOT_STOP)  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    have = {(a, lr) for a, lr, *_ in pilot_rows()}
    launch([Pl(a, PILOT_RATES[a][i]) for i in (0, 1) for a in arms if (a, PILOT_RATES[a][i]) not in have], jobs)
    while True:
        rows = pilot_rows()
        more = [(a, wider(rows, a)) for a in arms]
        more = [Pl(a, lr) for a, lr in more if lr is not None]
        if not more:
            break
        launch(more, jobs)
    rows = pilot_rows()
    for row in rows:
        print("  %s lr %g: %.4f bits (%d updates, %.0f s)" % row, flush=True)
    rates = OUT / "rates.json"
    pick = json.loads(rates.read_text()) if rates.exists() else {}
    pick.update({a: best(rows, a)[1] for a in arms})
    rates.write_text(json.dumps(pick))
    print(f"rates for the marked runs: {pick}", flush=True)


# ------------------------------------------------------------------------------------ digest
def digest():
    res = {}
    for p in sorted(OUT.glob("*_s?.json")):
        r = json.loads(p.read_text())
        if not p.name.startswith("pilot"):
            res[(r["arm"], r["seed"])] = r
    rows = pilot_rows()
    lines = [f"CL3 (circuit_lang3.py; {MARKS}): the cascade, with hold switches, with a looped layer, with both.",
             "C: the cascade (L2's wiring). CH: C with one cell in three of each layer a memory cell (a small "
             "capacitance and a hold switch that is shut most of the time). CK: C with its third layer a looped layer "
             "of CS4's cells. CKH: both. GRU: one layer.",
             f"Each about {TARGET:,} trained numbers; {UPDATES:,} updates of {B} readers x {L} characters of "
             f"talk_world.py's text; a reader is put to rest and given new sessions with chance 1 in "
             f"{round(1 / P_RESTART)} an update.",
             f"A reply is right only if every character of it is the arm's first choice. 'told': questions about things "
             f"the session told; 'not told': questions whose right reply is \"{tw.IDK}\".",
             f"'fresh': {cl.TEST_B} readers x {cl.TEST_CHARS:,} characters of sessions like practice's "
             f"({tw.PRACTICE_TURNS[0]}-{tw.PRACTICE_TURNS[1]} turns); 'long': sessions of {tw.LONG_TURNS[0]}-"
             f"{tw.LONG_TURNS[1]} turns, never practised. 'from rest': every reader starts the test at rest; 'carried "
             "on': from the state its practice stopped in. 'state threads': the mean of cups, count and light.", ""]
    if rows:
        lines.append(f"The pilot (seed {PILOT_SEED}, not marked): practice bits a character over updates {PILOT_STOP - 99}-"
                     f"{PILOT_STOP} of the full schedule, by starting rate; '*' is the rate the arm's marked runs use")
        for a, lr, bits, upd, sec in rows:
            star = " *" if best(rows, a)[1] == lr else "  "
            lines.append(f"  {a:4s} lr {lr:<7g} {bits:.4f}{star}  ({upd} updates, {sec / max(upd, 1):.3f} s/update)")
        lines.append("")
    lines.append("FROM REST")
    lines.append("arm  seed     lr   numbers size   bits | fresh: told not-told  tell change state-threads | long: told "
                 "not-told state-threads | s/update")
    for a in ARMS:
        for s in SEEDS:
            r = res.get((a, s))
            if r is None:
                continue
            f, lg = r["fresh"], r["long"]
            lines.append(f"{a:4s} {s:4d} {r['lr']:6g} {r['numbers']:9,d} {r['size']:4d} {f['bits']:6.4f} | {f['told']:11.2f} "
                         f"{f['untold']:8.2f} {f['tell']:5.1f} {f['change']:6.1f} {state_threads(f):13.2f} | "
                         f"{lg['told']:10.2f} {lg['untold']:8.2f} {state_threads(lg):13.2f} | "
                         f"{r['seconds'] / max(r['updates'], 1):8.3f}")
    lines += ["", "CARRIED ON",
              "arm  seed   bits | fresh: told not-told  tell change state-threads | long: told not-told state-threads"]
    for a in ARMS:
        for s in SEEDS:
            r = res.get((a, s))
            if r is None:
                continue
            f, lg = r["fresh_on"], r["long_on"]
            lines.append(f"{a:4s} {s:4d} {f['bits']:6.4f} | {f['told']:11.2f} {f['untold']:8.2f} {f['tell']:5.1f} "
                         f"{f['change']:6.1f} {state_threads(f):13.2f} | {lg['told']:10.2f} {lg['untold']:8.2f} "
                         f"{state_threads(lg):13.2f}")
    cuts = [(a, s, res[(a, s)]) for a in ("CK", "CKH") for s in SEEDS if (a, s) in res and "fresh_cut" in res[(a, s)]]
    if cuts:
        lines += ["", "The looped layer's register cut (fresh, from rest): told, and the state threads, whole and cut"]
        for a, s, r in cuts:
            lines.append(f"{a:4s} {s:4d}  told {r['fresh']['told']:6.2f} -> {r['fresh_cut']['told']:6.2f}   state threads "
                         f"{state_threads(r['fresh']):6.2f} -> {state_threads(r['fresh_cut']):6.2f}")
    marks_at = (100, 300, 600, 1000, 2000, 3000, 4000, 5000, 6000)
    lines += ["", "Practice bits a character at each hundred of updates named (seed 1)",
              "arm  " + " ".join(f"{u:>6d}" for u in marks_at)]
    for a in ARMS:
        r = res.get((a, 1))
        if r:
            by = {row["update"]: row["bits"] for row in r["log"]}
            lines.append(f"{a:4s} " + " ".join(f"{by[u]:6.3f}" if u in by else "     -" for u in marks_at))
    for title, key in (("by thread", "thread"), ("by the number of changes since the thing was first told", "changes"),
                       ("by the number of turns since it was last told or changed", "gap")):
        for name, label in (("fresh", "fresh, from rest"), ("long", "long, from rest")):
            got_rows = [(a, s, res[(a, s)][name][key]) for a in ARMS for s in SEEDS if (a, s) in res]
            if not got_rows:
                continue
            cols = list(got_rows[0][2])
            lines += ["", f"Questions about things told, {label}, {title} (per cent of replies right)",
                      "arm  seed " + " ".join(f"{c:>7s}" for c in cols)]
            for a, s, d in got_rows:
                lines.append(f"{a:4s} {s:4d} " + " ".join("      -" if d[c] is None else f"{d[c]:7.2f}" for c in cols))
    ends = [(a, s, res[(a, s)]) for a in CIRCUITS for s in SEEDS if (a, s) in res and res[(a, s)].get("look_end")]
    if ends:
        lines += ["", "The memory cells' switches after practice, by layer, on 16 readers x 512 characters from rest "
                      "(look() in circuit_lang3.py): the median of a gate's average over what it was built to average; "
                      "the share of small steps a switch is more than half open; the 10th, 50th and 90th per cent "
                      "points of the holding times in beats; for the looped layer (3) its other cells' mean gate. And "
                      "the gain the output voltages are read with (8 at the start)"]
        lines += [f"  {a} s{s}: {r['look_end']}; output gain {r.get('beta')}" for a, s, r in ends]
    lines += marks(res)
    samp = [(a, res[(a, 1)]["sample"]) for a in ARMS if (a, 1) in res]
    if samp:
        lines += ["", "A session typed to seed 1 of each arm, from rest (the line typed; the right reply; each arm's reply)"]
        for i, (q, want) in enumerate(zip(cl.SAMPLE, cl.SAMPLE_WANT)):
            lines.append(f"  {q}")
            lines.append(f"      right: {want}")
            for a, out in samp:
                lines.append(f"      {a:5s}: {out[i]}" + ("" if out[i] == want else "    <- wrong"))
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text)


# the marks' numbers, as the pass marks give them
M_V0, M1_GAIN, M2_GAIN, M3_STATE, M4_CUT, M5_GAP, M6_BEST, M7_GRU, M8_BITS = 10.0, 5.0, 5.0, 10.0, 10.0, 10.0, 10.0, 5.0, 0.02


def marks(res):
    """The marks' lines, each judged on every one of seeds 1-3."""
    have = lambda a: all((a, s) in res for s in SEEDS)  # noqa: E731
    word = lambda ok: "not all in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    val = lambda a, f, name="fresh": [f(res[(a, s)][name]) for s in SEEDS] if have(a) else []  # noqa: E731
    told = lambda r: r["told"]  # noqa: E731
    cmp_ = lambda u, v, ok: None if not (u and v) else all(ok(a, b) for a, b in zip(u, v))  # noqa: E731
    t = {a: val(a, told) for a in ARMS}
    on = {a: val(a, told, "fresh_on") for a in ARMS}
    stt = {a: val(a, state_threads) for a in ARMS}
    gap = {a: val(a, lambda r: r["gap"]["11+"]) for a in ARMS}
    bits = {a: val(a, lambda r: r["bits"]) for a in ARMS}
    v0 = {a: (None if not t[a] else all(abs(x - y) <= M_V0 for x, y in zip(t[a], on[a]))) for a in ARMS}
    cut = [state_threads(res[("CK", s)]["fresh_cut"]) for s in SEEDS] if have("CK") else []
    others = [max(x) for x in zip(t["C"], t["CH"], t["CK"])] if all(t[a] for a in ("C", "CH", "CK")) else []
    m8 = None if not all(bits[a] for a in CIRCUITS) else \
        all(b <= c + M8_BITS for a in ("CH", "CK", "CKH") for b, c in zip(bits[a], bits["C"]))
    out = ["", "MARKS (each on every one of seeds 1-3; fresh sessions from rest, questions about things told, unless said)",
           f"  V0  from rest and carried on agree within {M_V0:g} points, by arm: "
           + "; ".join(f"{a} {t[a]} / {on[a]}: {word(v0[a])}" for a in ARMS),
           f"  M1  hold switches help the cascade: CH {t['CH']} is {M1_GAIN:g} points or more above C {t['C']}: "
           f"{word(cmp_(t['CH'], t['C'], lambda a, b: a - b >= M1_GAIN))}",
           f"  M2  a looped layer helps the cascade: CK {t['CK']} is {M2_GAIN:g} points or more above C {t['C']}: "
           f"{word(cmp_(t['CK'], t['C'], lambda a, b: a - b >= M2_GAIN))}",
           f"  M3  the loop does what a cascade cannot: on the state threads CK {stt['CK']} is {M3_STATE:g} points or more "
           f"above C {stt['C']}: {word(cmp_(stt['CK'], stt['C'], lambda a, b: a - b >= M3_STATE))}",
           f"  M4  and it is the loop that does it: with the register cut CK's state threads {cut} are {M4_CUT:g} points "
           f"or more below whole {stt['CK']}: {word(cmp_(stt['CK'], cut, lambda a, b: a - b >= M4_CUT))}",
           f"  M5  switches keep things longer: at 11 turns or more since a thing was told CH {gap['CH']} is {M5_GAP:g} "
           f"points or more above C {gap['C']}: {word(cmp_(gap['CH'], gap['C'], lambda a, b: a - b >= M5_GAP))}",
           f"  M6  both together are best: CKH {t['CKH']} is {M6_BEST:g} points or more above C {t['C']} and no lower than "
           f"the better of C, CH and CK {others}: "
           f"{word(None if not (t['CKH'] and others) else all(a - c >= M6_BEST and a >= o for a, c, o in zip(t['CKH'], t['C'], others)))}",
           f"  M7  near the GRU: CKH {t['CKH']} is within {M7_GRU:g} points of the GRU {t['GRU']} or above it: "
           f"{word(cmp_(t['CKH'], t['GRU'], lambda a, b: a >= b - M7_GRU))}",
           f"  M8  the wording is not paid for it: the bits a character of CH {bits['CH']}, CK {bits['CK']} and CKH "
           f"{bits['CKH']} are each within {M8_BITS:g} of C's {bits['C']} or below: {word(m8)}"]
    if all(t[a] for a in CIRCUITS):
        mean = {a: round(float(np.mean(t[a])), 2) for a in CIRCUITS}
        out.append(f"  For rule 1: mean over seeds, told from rest: {mean}; the highest is {max(mean, key=mean.get)}")
    return out


# ------------------------------------------------------------------------------------ selftest
def _slow(net, x, st):
    """The same circuit worked the plain way: one small step at a time, every cell's step written out, no scan and
    no closed form. For the selftest only."""
    Bn, T = x.shape
    V_, W, dt = net.V, net.W, torch.float32
    v = {k: t.clone() for k, t in st.items()}
    cur_k = ly.K_MAX * torch.sigmoid(net.in_gain).to(dt)
    g_in = torch.sigmoid(net.in_leak.to(dt))
    e_in = torch.exp(-(g_in / (0.002 + (0.5 - 0.002) * torch.sigmoid(net.in_c.to(dt)))) * DT)

    def gates(i, mid):
        bk, d = net.banks[i], mid.shape[-1]
        a, b = bk.a.to(dt), bk.b.to(dt)
        return torch.sigmoid(mid * a[:d] + b[:d]), torch.sigmoid(mid * a[d:] + b[d:])

    def free(k, lay, ps, ns, v0):
        Wm, g_bias, g_leak, C = lay.physical(dt)
        G = torch.cat(ps + ns, -1) @ Wm.T
        up, dn = G[:, :lay.width] + g_bias, G[:, lay.width:] + g_leak
        tot = up + dn
        rate = tot * (DT / C)
        if k in net.switched:
            lg, pr, rs = getattr(net, f"sw_logit_g{k}"), getattr(net, f"sw_pair{k}"), getattr(net, f"sw_rest{k}")
            gh, th, hr = torch.sigmoid(lg) / lg.shape[1], torch.tanh(pr), 0.25 * torch.exp(rs)
            r = torch.cat(ps, -1)
            num = (gh * (1.0 + th) * r[:, None, :] + gh * (1.0 - th) * (1.0 - r[:, None, :])).sum(-1) + hr[0]
            u = num / (2.0 * gh.sum(1) + hr[0] + hr[1])
            idx = getattr(net, f"mem{k}")
            rate = rate.clone()
            rate[:, idx] = rate[:, idx] * torch.sigmoid(getattr(net, f"sw_gain{k}") * (u - getattr(net, f"sw_centre{k}")))
        a = torch.exp(-rate)
        return a * v0 + (1.0 - a) * up / tot

    out = []
    if net.loop:
        g, t = torch.sigmoid(net.k_logit_g) / net.k_logit_g.shape[1], torch.tanh(net.k_pair)
        gh, th = torch.sigmoid(net.s_logit_g) / net.s_logit_g.shape[1], torch.tanh(net.s_pair)
        hr = 0.25 * torch.exp(net.s_rest)
        gk, gc = net.k_kgain * net.k_sharp.clamp(-2.0, 2.0).exp(), net.k_centre
    for i in range(T):
        reg = torch.sigmoid(gk * (v["v3"] - gc)) if net.loop else None        # fixed for the beat
        for _ in range(S):
            new_in = e_in * v["v_in"] + (1.0 - e_in) * (F.one_hot(x[:, i], V_).to(dt) * cur_k / g_in)
            p0, n0 = gates(0, 0.5 * (v["v_in"] + new_in))
            new1 = free(1, net.L1, [p0], [n0], v["v1"])
            p1, n1 = gates(1, 0.5 * (v["v1"] + new1))
            new2 = free(2, net.L2, [p0, p1], [n0, n1], v["v2"])
            p2, n2 = gates(2, 0.5 * (v["v2"] + new2))
            if net.loop:
                r = torch.cat([p1, p2, reg], -1)[:, None, :]             # every source's rising gate; falling = 1 - r
                up = (g * (1.0 + t[0]) * r + g * (1.0 - t[0]) * (1.0 - r)).sum(-1) + torch.sigmoid(net.k_bias)
                dn = (g * (1.0 + t[1]) * r + g * (1.0 - t[1]) * (1.0 - r)).sum(-1) + torch.sigmoid(net.k_leak)
                u = ((gh * (1.0 + th) * r + gh * (1.0 - th) * (1.0 - r)).sum(-1) + hr[0]) / (2.0 * gh.sum(1) + hr[0] + hr[1])
                m = torch.sigmoid(net.s_gain * (u - net.s_centre))
                a = torch.exp(-(up + dn) * (DT / cl._cap(net.k_c)) * m)
                new3 = a * v["v3"] + (1.0 - a) * up / (up + dn)
                p3 = torch.sigmoid(gk * (0.5 * (v["v3"] + new3) - gc))
                n3 = 1.0 - p3
            else:
                new3 = free(3, net.L3, [p0, p1, p2], [n0, n1, n2], v["v3"])
                p3, n3 = gates(3, 0.5 * (v["v3"] + new3))
            new4 = free(4, net.L4, [p0, p1, p2, p3], [n0, n1, n2, n3], v["v4"])
            p4, n4 = gates(4, 0.5 * (v["v4"] + new4))
            newo = free(5, net.Lout, [p0, p1, p2, p3, p4], [n0, n1, n2, n3, n4], v["vo"])
            v = dict(v_in=new_in, v1=new1, v2=new2, v3=new3, v4=new4, vo=newo)
        out.append(net.beta.to(dt) * v["vo"])
    return torch.stack(out, 1), v


def check(dev):
    import scaling_check as sc
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    torch.manual_seed(0)
    x = torch.from_numpy(tw.readers(3, 6, 97)[:, :96].astype(np.int64)).to(dev)
    with torch.no_grad():
        # 1. C is L2LM at four small steps a beat
        mine, ref = Cascade(V, 24, 5, dev), sc.L2LM(V, seed=5, dev=dev, width=24)
        a, sa = mine(x, mine.start(6))
        b, sb = ref.forward_seq(x, ref.start(6), S, 0.020 / S, ckpt=False)
        d1 = float((a - b.float()).abs().max())
        tell("1. C gives scaling_check.L2LM's logits at four small steps a beat, and counts the same numbers", d1 < 2e-4
             and mine.trained() == ref.active_trainable_count(), f"largest difference {d1:.1e}; {mine.trained():,} numbers")
        # (the products are worked source layer by source layer here and in one piece there: on the card, where
        # products are rounded more coarsely, the two differ in the fifth decimal place; on processors in the sixth)
        # 2. CH with every switch open is C
        ch = Cascade(V, 24, 5, dev, hold=True)
        ch.force = {k: 1.0 for k in (1, 2, 3, 4)}
        d2 = float((ch(x, ch.start(6))[0] - a).abs().max())
        ch.force = {}
        start_up(ch, x[:, :64], 5)
        d2b = float((ch(x, ch.start(6))[0] - a).abs().max())
        tell("2. CH with every switch held open gives C's logits, and with its own start does not", d2 < 1e-5 and d2b > 1e-3,
             f"{d2:.1e}; {d2b:.1e}")
        # 3. the fast arithmetic against the plain way, for every build
        worst = {}
        for name in CIRCUITS:
            net = Cascade(V, 20, 4, dev, hold="H" in name, loop="K" in name)
            start_up(net, x[:, :64], 4)
            fast_lg, fast_st = net(x[:, :40], net.start(6))
            slow_lg, slow_st = _slow(net, x[:, :40], net.start(6))
            worst[name] = max(float((fast_lg - slow_lg).abs().max()),
                              max(float((fast_st[k] - slow_st[k]).abs().max()) for k in fast_st))
        tell("3. every build's fast arithmetic agrees with one small step at a time", max(worst.values()) < 2e-3,
             ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
        # 4. one stretch or two, and nothing from the future
        net = Cascade(V, 20, 4, dev, hold=True, loop=True)
        start_up(net, x[:, :64], 4)
        whole, _ = net(x, net.start(6))
        first, mid = net(x[:, :50], net.start(6))
        second, _ = net(x[:, 50:], mid)
        d4 = float((torch.cat([first, second], 1) - whole).abs().max())
        x2 = x.clone()
        x2[:, 60:] = (x2[:, 60:] + 1) % (V - 1)
        d4b = float((net(x2, net.start(6))[0][:, :60] - whole[:, :60]).abs().max())
        tell("4. CKH: a text read in two stretches gives what it gives in one; a later character changes nothing earlier",
             d4 < 1e-4 and d4b == 0.0, f"{d4:.1e}; {d4b:.1e}")
        # 5. the loop's cut
        net.cut = True
        d5 = float((net(x, net.start(6))[0] - whole).abs().max())
        net.cut = False
        tell("5. CKH: cutting the looped layer's register changes its replies", d5 > 1e-3, f"largest change {d5:.2f}")
        # 6. the start start_up gives the switches, and the trim
        big = Cascade(V, 48, 2, dev, hold=True, loop=True)
        xs = torch.from_numpy(tw.readers(2, 32, 257)[:, :256].astype(np.int64)).to(dev)
        start_up(big, xs, 2)
        lk = look(big, xs)
        fit = [lk[k]["gate_over_built"] for k in lk]
        opens = [lk[k]["more_than_half_open"] for k in lk]
        for k in big.switched:                               # knock every centre off, then trim twice
            getattr(big, f"sw_centre{k}").add_(0.05)
        big.s_centre.sub_(0.05)
        off = [look(big, xs)[k]["gate_over_built"] for k in lk]
        for _ in range(6):
            trim(big, xs, big.start(32))
        back = [look(big, xs)[k]["gate_over_built"] for k in lk]
        tell("6. start_up: a memory cell's gate averages what its holding time asks and is rarely more than half open; "
             "the looped layer's other switches start near CS4's 0.88; trim brings centres that were moved back",
             all(0.7 < v < 1.4 for v in fit) and all(o < 0.1 for o in opens) and 0.75 < lk["3"]["others_mean_gate"] < 0.95
             and all(0.5 < v < 2.0 for v in back) and all(abs(math.log(max(v, 1e-9))) > 1.0 for v in off)
             and big.n_mem() == 16 and int(big.s_mem.sum()) == 16,
             f"gate over built, by layer {fit}; more than half open {opens}; the looped layer's others "
             f"{lk['3']['others_mean_gate']}; after moving the centres {off}, after trimming {back}; holding times "
             f"{[lk[k]['hold_10_50_90'] for k in lk]}")
    # 7. the practice text with restarts
    X, Y, R = practice_text(9, 40)
    starts = [(b, u) for u in range(40) for b in range(B) if R[u, b]]
    inside = True
    for b in range(4):                                       # Y is X one character on, except across a restart
        cuts = {u * L for (bb, u) in starts if bb == b}
        keep = np.array([i + 1 not in cuts for i in range(40 * L - 1)])
        inside &= bool((Y[b, :-1][keep] == X[b, 1:][keep]).all())
    heads = all(tw.decode(X[b, u * L:u * L + 3]) == "Q: " for b, u in starts) and all(tw.decode(X[b, :3]) == "Q: " for b in range(B))
    share = R[1:].mean()
    tell("7. practice text: every piece starts a session, Y is the character after X inside a piece, restarts come at "
         f"about 1 in {round(1 / P_RESTART)}", inside and heads and 0.5 * P_RESTART < share < 2.0 * P_RESTART and not R[0].any(),
         f"{len(starts)} restarts in 40 updates of {B} readers ({share:.4f} a reader an update)")
    # 8. sizes
    sizes = {a: (width_for(a), Cascade(V, width_for(a), 1, "cpu", hold="H" in a, loop="K" in a).trained()) for a in CIRCUITS}
    gru = sum(p.numel() for p in GRULM(V, matched_hidden(V, TARGET)).parameters())
    tell("8. every arm trains about a million numbers", all(abs(n - TARGET) < 0.012 * TARGET for _, n in sizes.values())
         and abs(gru - TARGET) < 0.012 * TARGET, f"{sizes}; GRU {gru:,}")
    # 9. rest() and a little practice
    arm = Arm("CKH", 1, dev, target=40_000, cal=x[:, :64])
    st = arm.net(x, arm.net.start(6))[1]
    pick = torch.tensor([True, False, True, False, False, False], device=dev)
    back = arm.rest(st, pick)
    fresh = arm.net.start(6)
    good9 = all(bool((back[k][pick] == fresh[k][pick]).all()) and bool((back[k][~pick] == st[k][~pick]).all()) for k in st)
    garm = Arm("GRU", 1, dev, target=40_000)
    h = garm.run(x, None)[1]
    hb = garm.rest(h, pick)
    good9 &= bool((hb[:, pick] == 0).all()) and bool((hb[:, ~pick] == h[:, ~pick]).all())
    opt = torch.optim.Adam(arm.live, lr=0.05)
    losses, stp = [], arm.start(6)
    for _ in range(30):
        lg, stp = arm.run(x[:, :-1], stp, train=True)
        loss = F.cross_entropy(lg.reshape(-1, V), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(arm.live, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    tell("9. rest() puts the picked readers back to rest and leaves the others; thirty updates lower CKH's loss",
         good9 and losses[-1] < 0.9 * losses[0], f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    # 10. the gradients of the fast arithmetic against the plain way's
    worst10 = {}
    for name in CIRCUITS:
        net = Cascade(V, 12, 3, dev, hold="H" in name, loop="K" in name)
        start_up(net, x[:, :64], 3)
        got = []
        for way in (lambda: net(x[:, :24], net.start(6))[0], lambda: _slow(net, x[:, :24], net.start(6))[0]):
            net.zero_grad(set_to_none=True)
            F.cross_entropy(way().reshape(-1, V), x[:, 1:25].reshape(-1)).backward()
            got.append({n_: p_.grad.detach().clone() for n_, p_ in net.named_parameters() if p_.grad is not None})
        top = max(float(g_.abs().max()) for g_ in got[1].values())
        worst10[name] = max(float((got[0][n_] - got[1][n_]).abs().max()) for n_ in got[1]) / max(top, 1e-12)
        same_set = set(got[0]) == set(got[1])
    tell("10. every build's gradients by the fast arithmetic agree with the plain way's, one small step at a time",
         max(worst10.values()) < 2e-3 and same_set, ", ".join(f"{k} {v:.1e}" for k, v in worst10.items()) + " of the largest gradient")
    if dev == "cuda":
        cl.fast(True)
        for name in ARMS:
            arm = Arm(name, 1, dev, cal=torch.from_numpy(tw.readers(1, 64, 65)[:, :64].astype(np.int64)))
            xb = torch.from_numpy(tw.readers(1, B, L + 1).astype(np.int64)).to(dev)
            opt, stp = torch.optim.Adam(arm.live, lr=0.01), arm.start(B)
            for i in range(6):
                if i == 2:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                lg, stp = arm.run(xb[:, :-1], stp, train=True)
                loss = F.cross_entropy(lg.reshape(-1, V), xb[:, 1:].reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            print(f"  timing {name}: {(time.perf_counter() - t0) / 4:.3f} s an update, "
                  f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB at most so far", flush=True)
        cl.fast(False)
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "pilot", "all", "digest"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--fast", action="store_true", help="compile the looped layer's beat function")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--arms", default=",".join(ARMS), help="the arms to pilot or run now, for example C,CH,GRU")
    a = ap.parse_args()
    arms = tuple(a.arms.split(","))
    assert set(arms) <= set(ARMS), f"arms are {ARMS}"
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if a.fast and dev == "cuda":
        cl.fast(True)
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    elif a.cmd == "run":
        run(a.arm, a.seed, dev, a.lr, a.tag, a.stop)
    elif a.cmd == "pilot":
        pilot(a.jobs, arms)
    elif a.cmd == "all":
        pick = json.loads((OUT / "rates.json").read_text())
        assert set(arms) <= set(pick), "the pilot has not chosen a rate for every arm asked for"
        todo = [(arm, s, pick[arm], "", None) for s in SEEDS for arm in ("GRU", "CKH", "CK", "CH", "C")
                if arm in arms and not (OUT / f"{arm}_s{s}.json").exists()]
        launch(todo, a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
