"""CH1: the circuit hand on a toy pointer world (14 December 2026).
Marks and predictions, written before this script existed: pass_marks_ch1_circuit_hand_toy.txt (3:40 pm Sydney time,
with its NOTEs).

Y8's pointer world (vision_eye.py's rules: a target appears, the teacher waits, reaches and stops) with no screen:
the lanes carry what a good front end would give. Two worlds:
  LIT    the slot is given (C2c's situation): the hand, "full", and the target's offset from the pointer as levels
  FLASH  the target's place is shown for 3 ticks on 'where' lanes, then nothing until the pointer is within the sharp
         eye's reach (C2b's situation): the network has to keep the place itself
Arms:
  G      a GRU with Y8's head, reading the lanes as numbers (the ceiling)
  L0     C2b's circuit at toy size: layered.py's two-gate ConductanceLayer, every lane read through one rising gate
  LB     L0 plus a receptor bank (8 more rising gates) on every lane that carries a level
  LBH    (FLASH) LB with its second layer replaced by enable nodes and hold cells: cells wired to the 'where' lanes
         only, behind a switch, so that between flashes they are isolated capacitors
Practice is Y8's DAgger recipe at toy size; the test is Y8's bench (200 fresh streams of 30 s, the network driving).
Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u hand_toy.py check
  python -I -B -u hand_toy.py run --world LIT|FLASH --arm G|L0|LB|LBH --seed 1 [--updates 1500]
  python -I -B -u hand_toy.py digest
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

import layered as ly  # noqa: E402
from model.circuit import K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "hand_toy"
S, VMAX, GAIN, STOP, HIT = 128.0, 6.0, 0.25, 0.5, 1.5     # Y8's screen side, top speed, teacher's gain, stop, hit
KX, FOV, BUMP = 16, 16.0, 0.7                              # 'where' lanes an axis; the sharp eye's reach; bump width
FLASH_T = GONE_T = DIS_T = 3
P_POWER_TARGET = 0.3
EV_TARGET, EV_HIT, EV_GONE, EV_MISSED, EV_DISTRACT = 1, 2, 3, 4, 5
WORLDS = ("LIT", "FLASH")
ARMS = {"LIT": ("G", "L0", "LB"), "FLASH": ("G", "LB", "LBH")}
S_SUB = 2
DT_SUB = 0.02 / S_SUB
KB = 8                                                     # gates in a receptor bank
W, WH = 48, 32                                             # layer width; enable nodes and hold cells (one a lane)
W_OF = {("LIT", "L0"): 57}                                 # L0 has no bank links, so it gets wider layers instead
SW_GAIN = 24.0                                             # the hold switch's starting gain (pass marks, NOTE 1)
GRU_H = {"LIT": 166, "FLASH": 172}                         # set so the arms' trainable counts agree (selftest 6)
B_TRAIN, T_TRAIN, RESET_P = 64, 128, 0.0125
CENTRES = (np.arange(KX) + 0.5) * S / KX


def lanes_of(world):
    return 9 if world == "LIT" else 4 + 2 * KX + 1 + 4 + 1


def level_lanes(world):
    """(hand lanes, offset lanes, the offsets' thresholds as lane levels)."""
    if world == "LIT":
        return [0, 1, 2, 3], [5, 6, 7, 8], [0.5 * 2 ** k / S for k in range(KB)]
    o = 4 + 2 * KX + 1
    return [0, 1, 2, 3], [o, o + 1, o + 2, o + 3], [0.125 * 2 ** k / FOV for k in range(KB)]


def where_lanes():
    return list(range(4, 4 + 2 * KX))


def bump(c):
    return np.exp(-0.5 * ((c[:, None] - CENTRES[None, :]) / (BUMP * S / KX)) ** 2)


def split(q):
    return np.stack([np.maximum(q[:, 0], 0), np.maximum(-q[:, 0], 0), np.maximum(q[:, 1], 0),
                     np.maximum(-q[:, 1], 0)], 1)


# ------------------------------------------------------------------------------------ the world
class World:
    """B streams of Y8's pointer world, without the screen."""

    def __init__(self, B, seed, kind):
        self.B, self.kind = B, kind
        self.r = np.random.default_rng(seed)
        self.pos, self.tgt, self.dpos = (np.zeros((B, 2)) for _ in range(3))
        self.has, self.first = np.zeros(B, dtype=bool), np.zeros(B, dtype=bool)
        self.phase, self.timer, self.react, self.since, self.flash, self.gone, self.dis = (
            np.zeros(B, dtype=np.int64) for _ in range(7))
        self.damp = np.zeros(B)
        self.power_on(np.ones(B, dtype=bool))

    def power_on(self, m):
        r, n = self.r, int(m.sum())
        if not n:
            return
        self.pos[m] = r.uniform(2.0, S - 3.0, (n, 2))
        self.has[m], self.first[m] = False, False
        self.phase[m], self.timer[m] = 0, r.integers(50, 201, n)
        for c in (self.react, self.since, self.flash, self.gone, self.dis):
            c[m] = 0
        self._new_target(m & (r.random(self.B) < P_POWER_TARGET), first=True)

    def _new_target(self, m, first=False):
        r = self.r
        for b in np.nonzero(m)[0]:
            for _ in range(50):
                c = r.uniform(2.5, S - 3.5, 2)
                if np.linalg.norm(c - self.pos[b]) >= 24.0:
                    break
            self.tgt[b] = c
            self.has[b], self.first[b] = True, first
            self.phase[b], self.react[b], self.since[b], self.flash[b] = 1, r.integers(10, 16), 0, FLASH_T

    def teacher(self):
        """(move, velocity) the teacher wants at the current state."""
        d = self.tgt - self.pos
        act = self.has & (self.react == 0) & (np.linalg.norm(d, axis=1) > STOP)
        v = d * GAIN
        v = v * np.minimum(1.0, VMAX / np.maximum(np.linalg.norm(v, axis=1), 1e-9))[:, None]
        v[~act] = 0.0
        return act, v

    def step(self, drive, move, v):
        """One tick. Streams with drive follow the commands (move, v); the others follow the teacher, with Y8's
        pushes. Returns each stream's event."""
        r, B = self.r, self.B
        ev = np.zeros(B, dtype=np.int8)
        for c in (self.flash, self.gone, self.dis):
            np.maximum(c - 1, 0, out=c)
        tm, tv = self.teacher()
        mt = ~drive & tm
        self.pos[mt] += tv[mt] + r.normal(0.0, 0.2, (int(mt.sum()), 2))
        push = ~drive & self.has & (r.random(B) < 0.03)
        self.pos[push] += r.normal(0.0, 2.0, (int(push.sum()), 2))
        mn = drive & move
        if mn.any():
            n = np.linalg.norm(v, axis=1)
            self.pos[mn] += (v * np.where(n > VMAX, VMAX / np.maximum(n, 1e-9), 1.0)[:, None])[mn]
        np.clip(self.pos, 1.0, S - 2.0, out=self.pos)
        idle = self.phase == 0
        busy = ~idle
        self.timer[idle] -= 1
        fire = idle & (self.timer <= 0)
        coin = r.random(B) < 0.5
        newt, dist_ev = fire & coin, fire & ~coin
        self._new_target(newt)
        ev[newt] = EV_TARGET
        nd = int(dist_ev.sum())
        if nd:
            self.dis[dist_ev], self.dpos[dist_ev] = DIS_T, r.uniform(2.5, S - 3.5, (nd, 2))
            self.damp[dist_ev], self.timer[dist_ev] = r.uniform(0.25, 0.45, nd), r.integers(50, 201, nd)
            ev[dist_ev] = EV_DISTRACT
        self.since[busy] += 1
        self.react[busy & (self.react > 0)] -= 1
        dist = np.linalg.norm(self.tgt - self.pos, axis=1)
        hit = busy & (self.phase == 1) & (dist <= np.where(drive, HIT, STOP))
        hold = busy & (self.phase == 2)
        self.timer[hold] -= 1
        gone = hold & (self.timer <= 0)
        miss = busy & (self.phase == 1) & ~hit & drive & (self.since > 150)
        self.phase[hit], self.timer[hit] = 2, r.integers(25, 51, int(hit.sum()))
        ev[hit] = EV_HIT
        end = gone | miss
        self.has[end], self.phase[end], self.timer[end] = False, 0, r.integers(50, 201, int(end.sum()))
        self.gone[end] = GONE_T
        ev[gone], ev[miss] = EV_GONE, EV_MISSED
        return ev

    def lanes(self):
        h = self.pos / S
        d = (self.tgt - self.pos) * self.has[:, None]
        hand = np.stack([h[:, 0], h[:, 1], 1.0 - h[:, 0], 1.0 - h[:, 1]], 1)
        if self.kind == "LIT":
            X = np.concatenate([hand, self.has[:, None].astype(float), split(d / S)], 1)
        else:
            fl, ds = (self.flash > 0)[:, None], ((self.dis > 0) * self.damp)[:, None]
            wx = bump(self.tgt[:, 0]) * fl + bump(self.dpos[:, 0]) * ds
            wy = bump(self.tgt[:, 1]) * fl + bump(self.dpos[:, 1]) * ds
            seen = self.has & (np.abs(d) < FOV).all(1)
            X = np.concatenate([hand, wx, wy, seen[:, None], split(d / FOV) * seen[:, None],
                                (self.gone > 0)[:, None]], 1)
        return np.clip(X, 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------------------------ the networks
class ToyGRU(nn.Module):
    def __init__(self, world, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.world, self.arm = world, "G"
        self.gru = nn.GRU(lanes_of(world), GRU_H[world], batch_first=True)
        self.head = nn.Linear(GRU_H[world], 3)

    def start(self, B):
        return torch.zeros(1, B, self.gru.hidden_size)

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        z = self.head(o)
        return z[..., 0], VMAX * torch.tanh(z[..., 1:3]), h

    def prepare(self):
        return None

    def tick(self, x, h, P=None):
        m, v, h = self.forward(x[:, None], h)
        return m[:, 0], v[:, 0], h

    def trainable(self):
        return sum(p.numel() for p in self.parameters())


def _set_cap(layer, lo, hi, gen):
    """Start a layer's capacitances log-uniformly between lo and hi."""
    with torch.no_grad():
        C = torch.exp(math.log(lo) + torch.rand(layer.width, generator=gen, dtype=torch.float64) * math.log(hi / lo))
        u = (torch.log(C / layer.cap_lo) / layer.log_span).clamp(1e-5, 1.0 - 1e-5)
        layer.c.copy_(torch.log(u / (1.0 - u)))


class HandCircuit(nn.Module):
    """C2b's circuit (vision_circuit_eye.py's PFC) at toy size, with the two additions CH1 tests."""

    def __init__(self, world, arm, seed, width=None):
        super().__init__()
        torch.manual_seed(seed)
        dev = torch.device("cpu")
        self.world, self.arm = world, arm
        self.bank, self.hold = arm in ("LB", "LBH"), arm == "LBH"
        NC = self.NC = lanes_of(world)
        f64 = dict(dtype=torch.float64)
        self.in_gain = nn.Parameter(torch.zeros((), **f64))
        self.c_in = nn.Parameter(torch.full((NC,), -8.0, **f64))
        self.w_leak_in = nn.Parameter(torch.full((NC,), _logit(0.9), **f64))
        NB = 0
        if self.bank:
            hand, off, thr_o = level_lanes(world)
            vs = 1.0 / 0.9                                   # a follower's volts per unit of lane level at the start
            thr_h = (torch.arange(KB, **f64) + 0.5) / KB     # 0.06 .. 0.94 (B2's bank)
            a_h = torch.full((len(hand), KB), 12.0, **f64)
            b_h = (-12.0 * vs * thr_h).expand(len(hand), KB)
            thr_o = torch.tensor(thr_o, **f64)
            a_o = (4.0 / (vs * thr_o)).expand(len(off), KB)
            b_o = torch.full((len(off), KB), -4.0, **f64)
            self.register_buffer("bank_src", torch.tensor([i for i in hand + off for _ in range(KB)]))
            self.bank_a = nn.Parameter(torch.cat([a_h, a_o]).reshape(-1).clone())
            self.bank_b = nn.Parameter(torch.cat([b_h, b_o]).reshape(-1).clone())
            NB = self.bank_src.numel()
        NR = self.NR = NC + NB                               # sources read through rising gates only
        w = width or W_OF.get((world, arm), W)
        self.widths = [w, WH, WH, w, w] if self.hold else [w, w, w, w]
        self.rest = [0.5, 0.0, 0.0, 0.5, 0.5] if self.hold else [0.5] * 4
        kw = dict(rise_only_first=NR, log_cap=True, cap_hi=2.0)
        self.layers = nn.ModuleList()
        self.gate_a, self.gate_b = nn.ParameterList(), nn.ParameterList()
        a, b = ly._init_node_gates(NC, 2, seed * 31 + 100, dev, identity=True)
        self.gate_a.append(nn.Parameter(a))
        self.gate_b.append(nn.Parameter(b))
        d = NR
        for k, w in enumerate(self.widths):
            self.layers.append(ly.ConductanceLayer(d, w, 2, seed + 1 + k, dev, **kw))
            a, b = ly._init_node_gates(w, 2, seed * 31 + 101 + k, dev)
            self.gate_a.append(nn.Parameter(a))
            self.gate_b.append(nn.Parameter(b))
            d += w
        self.Lout = ly.ConductanceLayer(d, 6, 2, seed + 9, dev, **kw)
        active = 22.0 if self.bank else 3.0                  # input gates on at once, roughly (C2b's rule)
        gen = torch.Generator().manual_seed(seed * 53 + 7)
        for layer in list(self.layers) + [self.Lout]:
            self._scale_init(layer, active, gen)
        if self.hold:
            self._wire_hold(gen)
        self.beta = nn.Parameter(torch.tensor(8.0, **f64))
        self.STATE = NC + sum(self.widths) + 6

    def _scale_init(self, layer, active, gen):
        """C2b's starting values: the input links share a conductance of about 0.3 among the gates usually on; the
        links from layers below start by layered.py's fan-in rule."""
        NR, d_in = self.NR, layer.d_in
        nh = d_in - NR
        with torch.no_grad():
            w_in = _logit(0.3 / active)
            layer.w_up[:, :NR] = w_in + 0.5 * torch.randn(layer.width, NR, generator=gen)
            layer.w_dn[:, :NR] = w_in + 0.5 * torch.randn(layer.width, NR, generator=gen)
            if nh:
                w_h = _logit(min(max(1.0 / (0.3 * 2 * nh), 1e-5), 0.5))
                for lo in (NR, d_in + NR):
                    layer.w_up[:, lo:lo + nh] = w_h + 0.5 * torch.randn(layer.width, nh, generator=gen)
                    layer.w_dn[:, lo:lo + nh] = w_h + 0.5 * torch.randn(layer.width, nh, generator=gen)

    def _wire_hold(self, gen):
        """Starting values of the enable nodes (layer 1) and the hold cells (layer 2). Everything stays trainable."""
        en, hd = self.layers[1], self.layers[2]
        wl = where_lanes()
        gone = self.NC - 1
        with torch.no_grad():
            # enable nodes: rest near 0 V, pulled up by any strong 'where' activity, fast
            en.w_up.copy_(_logit(3e-4) + 0.3 * torch.randn(en.w_up.shape, generator=gen))
            en.w_dn.copy_(_logit(3e-4) + 0.3 * torch.randn(en.w_dn.shape, generator=gen))
            en.w_up[:, wl] = _logit(0.5) + 0.3 * torch.randn(WH, len(wl), generator=gen)
            en.w_bias.fill_(_logit(1e-3))
            en.w_leak.fill_(_logit(0.3))
            _set_cap(en, 0.003, 0.006, gen)
            # hold cells: linked to the 'where' lanes and "gone" only, with almost no bias or leak. Cell k follows
            # lane k: pulled up by its own lane, down by the other lanes of its axis, and down by "gone".
            mask = torch.zeros_like(hd.mask)
            mask[:, wl] = 1.0
            mask[:, gone] = 1.0
            hd.mask.copy_(mask)
            hd.w_up.fill_(_logit(1e-3))
            hd.w_dn.fill_(_logit(1e-3))
            for k in range(WH):
                ax = wl[:KX] if k < KX else wl[KX:]
                hd.w_dn[k, ax] = _logit(0.3)
                hd.w_up[k, wl[k]] = _logit(0.7)
                hd.w_dn[k, wl[k]] = _logit(1e-3)
            hd.w_dn[:, gone] = _logit(0.5)
            hd.w_bias.fill_(-18.0)
            hd.w_leak.fill_(-18.0)
            _set_cap(hd, 0.004, 0.012, gen)
        self.sw_a = nn.Parameter(torch.full((WH,), SW_GAIN, dtype=torch.float64))
        self.sw_b = nn.Parameter(torch.full((WH,), -SW_GAIN * 0.6, dtype=torch.float64))

    def trainable(self):
        tot = sum(p.numel() for p in self.parameters())
        dead = sum(2 * int((layer.mask == 0).sum().item()) for layer in list(self.layers) + [self.Lout])
        return tot - dead

    def start(self, B):
        return torch.zeros(1, B, self.STATE)

    def _unpack(self, st):
        NC = self.NC
        vs, o = [], NC
        for w, r in zip(self.widths, self.rest):
            vs.append(st[:, o:o + w] + r)
            o += w
        return st[:, :NC], vs, st[:, o:] + 0.5

    def _pack(self, v_in, vs, vo):
        return torch.cat([v_in] + [v - r for v, r in zip(vs, self.rest)] + [vo - 0.5], -1)[None]

    def _in_gates(self, m_in):
        r = [torch.sigmoid(self.gate_a[0][:self.NC].float() * m_in + self.gate_b[0][:self.NC].float())]
        if self.bank:
            r.append(torch.sigmoid(self.bank_a.float() * m_in[..., self.bank_src] + self.bank_b.float()))
        return r

    def _node_gates(self, k, m):
        a, b, n = self.gate_a[k + 1].float(), self.gate_b[k + 1].float(), m.shape[-1]
        return torch.sigmoid(a[:n] * m + b[:n]), torch.sigmoid(a[n:] * m + b[n:])

    def _switch(self, m_en):
        return torch.sigmoid(self.sw_a.float() * m_en + self.sw_b.float())

    def _in_coeffs(self):
        C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(self.c_in.float())
        g_in = torch.sigmoid(self.w_leak_in.float())
        a = torch.exp(-g_in * (DT_SUB / C_in))
        return a, (1.0 - a) / g_in.clamp_min(1e-12), (K_MAX * torch.sigmoid(self.in_gain)).float()

    @staticmethod
    def _coeffs(P, width, s_mid, sw=None):
        Wm, g_bias, g_leak, C = P
        G = s_mid @ Wm.T
        up = G[..., :width] + g_bias
        tot = (up + G[..., width:] + g_leak).clamp_min(1e-12)
        log_a = -tot * (DT_SUB / C) if sw is None else -sw * tot * (DT_SUB / C)
        return torch.exp(log_a), (-torch.expm1(log_a)) * (up * ly.V_S) / tot

    def _read(self, vo):
        beta = self.beta.float()
        return beta * (vo[..., 0] - vo[..., 1]), VMAX * torch.tanh(beta * (vo[..., 2:4] - vo[..., 4:6]))

    def forward(self, x, h=None):
        """A window of T ticks in one pass, by layered.py's exact scan. x: (B, T, lanes)."""
        B, T, NC = x.shape
        N = T * S_SUB
        st = (self.start(B) if h is None else h)[0].float()
        v0_in, v0, v0_out = self._unpack(st)
        a_in, b_in, k_in = self._in_coeffs()
        I = (x.float() * k_in)[:, :, None, :].expand(B, T, S_SUB, NC).reshape(B, N, NC)
        v_in = ly.parallel_scan(a_in.expand(B, N, NC), b_in * I, v0_in)
        mid = lambda v: 0.5 * (v[:, :-1] + v[:, 1:])  # noqa: E731
        r, f = self._in_gates(mid(v_in)), [torch.zeros(B, N, self.NR)]
        vs, m_prev = [], None
        for k, layer in enumerate(self.layers):
            s_mid = torch.cat(r + f, -1)
            if self.hold and k == 2:
                a, b = self._coeffs(layer.physical(), layer.width, s_mid, self._switch(m_prev))
                v = ly.parallel_scan(a, b, v0[k])
            else:
                v = layer.forward_scan(s_mid, v0[k], DT_SUB)
            m_prev = mid(v)
            rk, fk = self._node_gates(k, m_prev)
            r.append(rk)
            f.append(fk)
            vs.append(v)
        vo_all = self.Lout.forward_scan(torch.cat(r + f, -1), v0_out, DT_SUB)
        move, vel = self._read(vo_all[:, S_SUB::S_SUB])
        return move, vel, self._pack(v_in[:, -1], [v[:, -1] for v in vs], vo_all[:, -1])

    def prepare(self):
        """Everything a tick needs that does not change within a window."""
        return dict(inp=self._in_coeffs(), layers=[layer.physical() for layer in self.layers],
                    out=self.Lout.physical())

    def tick(self, x, h, P):
        """One tick, substep by substep (the same arithmetic as forward, without the scan). x: (B, lanes)."""
        v_in, vs, vo = self._unpack(h[0].float())
        vs = list(vs)
        a_in, b_in, k_in = P["inp"]
        I = x.float() * k_in
        zeros = torch.zeros(x.shape[0], self.NR)
        for _ in range(S_SUB):
            v_new = a_in * v_in + b_in * I
            r, f = self._in_gates(0.5 * (v_in + v_new)), [zeros]
            v_in, m_prev = v_new, None
            for k, layer in enumerate(self.layers):
                s_mid = torch.cat(r + f, -1)
                sw = self._switch(m_prev) if (self.hold and k == 2) else None
                a, b = self._coeffs(P["layers"][k], layer.width, s_mid, sw)
                v_new = a * vs[k] + b
                m_prev = 0.5 * (vs[k] + v_new)
                rk, fk = self._node_gates(k, m_prev)
                r.append(rk)
                f.append(fk)
                vs[k] = v_new
            a, b = self._coeffs(P["out"], 6, torch.cat(r + f, -1))
            vo = a * vo + b
        move, vel = self._read(vo)
        return move, vel, self._pack(v_in, vs, vo)


def make(world, arm, seed):
    return ToyGRU(world, seed) if arm == "G" else HandCircuit(world, arm, seed)


# ------------------------------------------------------------------------------------ practice (Y8's DAgger recipe)
def collect(world, net, h, T, p_net, reset_p, rng):
    """One window: the network drives a stream with chance p_net; the answers are the teacher's for each state."""
    B = world.B
    reset = rng.random(B) < reset_p
    drive = rng.random(B) < p_net
    h = h * torch.from_numpy(~reset).float()[None, :, None]
    world.power_on(reset)
    X = np.zeros((B, T, lanes_of(world.kind)), dtype=np.float32)
    mv, vel = np.zeros((B, T), dtype=np.float32), np.zeros((B, T, 2), dtype=np.float32)
    nm, nv, hg = np.zeros(B, dtype=bool), np.zeros((B, 2)), h
    P = net.prepare() if drive.any() else None
    for t in range(T):
        X[:, t] = world.lanes()
        tm, tv = world.teacher()
        mv[:, t], vel[:, t] = tm, tv
        if drive.any():
            with torch.no_grad():
                lm, vv, hg = net.tick(torch.from_numpy(X[:, t]), hg, P)
            nm, nv = (lm > 0).numpy(), vv.double().numpy()
        world.step(drive, nm, nv)
    return X, mv, vel, h


def loss_of(net, X, mv, vel, h):
    lm, lv, hn = net(X, h)
    l_move = F.binary_cross_entropy_with_logits(lm, mv)
    l_vel = (((lv - vel) / VMAX) ** 2).sum(-1).mul(mv).sum() / mv.sum().clamp(min=1.0)
    return l_move + 4.0 * l_vel, l_move, l_vel, lm, hn


def train(world_kind, arm, seed, updates=1500, B=B_TRAIN, T=T_TRAIN, quiet=False):
    torch.manual_seed(seed)
    net = make(world_kind, arm, seed)
    lr0 = 1e-3 if arm == "G" else 0.02
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    world = World(B, [seed, 22], world_kind)
    rng = np.random.default_rng([seed, 21])
    h = net.start(B)
    if not quiet:
        print(f"hand_toy {world_kind} {arm} s{seed}: {net.trainable():,} trainable, {lanes_of(world_kind)} lanes; "
              f"{updates} updates of {B} streams x {T} ticks, DAgger, lr {lr0}", flush=True)
    log, recent, t0 = [], [], time.perf_counter()
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / (updates / 3.0))
        X, mv, vel, h = collect(world, net, h, T, p_net, RESET_P if u else 1.0, rng)
        X, mv, vel = torch.from_numpy(X), torch.from_numpy(mv), torch.from_numpy(vel)
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, lm, hn = loss_of(net, X, mv, vel, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        recent.append([l_move.item(), l_vel.item(), ((lm.detach() > 0).float() == mv).float().mean().item()])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            move_right_pct=round(100 * float(a[2]), 2)))
            if not quiet:
                print(f"{time.strftime('%H:%M:%S')} {world_kind} {arm} s{seed} update {u + 1:5d}/{updates}  move "
                      f"{a[0]:.4f} ({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  "
                      f"{(time.perf_counter() - t0) / (u + 1):.3f} s/update", flush=True)
    return net, log, round(time.perf_counter() - t0, 1)


# ------------------------------------------------------------------------------------ the test (Y8's bench)
def bench(net, world_kind, B=200, T=1500, seed=7, probe=False):
    """Closed loop from power-on. net None: the teacher's own answers drive (the selftest)."""
    world = World(B, [seed, 99], world_kind)
    drive = np.ones(B, dtype=bool)
    cur, first = world.has.copy(), world.first.copy()
    t0, hit_t = np.zeros(B, dtype=np.int64), np.full(B, -1, dtype=np.int64)
    stop_sum, stop_n = np.zeros(B), np.zeros(B, dtype=np.int64)
    st_open, st_start, st_quiet = ~world.has, np.zeros(B, dtype=np.int64), np.ones(B, dtype=bool)
    targets, stretches, sw_rest, sw_flash = [], [], [], []
    h = net.start(B) if net is not None else None
    P = net.prepare() if net is not None else None

    def close(b):
        targets.append((bool(first[b]), int(hit_t[b]), float(stop_sum[b] / stop_n[b]) if stop_n[b] else None))

    for t in range(T):
        x = world.lanes()
        if net is None:
            mv, v = world.teacher()
        else:
            with torch.no_grad():
                lm, vv, h = net.tick(torch.from_numpy(x), h, P)
            mv, v = (lm > 0).numpy(), vv.double().numpy()
            if probe and getattr(net, "hold", False):
                with torch.no_grad():
                    o = net.NC + net.widths[0]
                    sw = net._switch(h[0][:, o:o + WH].float() + net.rest[1]).median(1).values.numpy()
                fl = world.flash > 0
                sw_flash.extend(sw[fl].tolist())
                sw_rest.extend(sw[~fl & (world.dis == 0)][:8].tolist())
        st_quiet[st_open & mv] = False
        ev = world.step(drive, mv, v)
        hit = (ev == EV_HIT) & cur
        hit_t[hit] = t + 1 - t0[hit]
        holding = cur & (world.phase == 2) & world.has
        dist = np.linalg.norm(world.tgt - world.pos, axis=1)
        stop_sum[holding] += dist[holding]
        stop_n[holding] += 1
        new = ev == EV_TARGET
        for b in np.nonzero(new & st_open)[0]:
            stretches.append(bool(st_quiet[b]))
        st_open[new] = False
        cur[new], first[new], t0[new], hit_t[new], stop_sum[new], stop_n[new] = True, False, t + 1, -1, 0.0, 0
        end = (ev == EV_GONE) | (ev == EV_MISSED)
        for b in np.nonzero(end)[0]:
            close(b)
        cur[end] = False
        st_open[end], st_start[end], st_quiet[end] = True, t + 1, True
    for b in range(B):
        if st_open[b] and T - st_start[b] >= 50:
            stretches.append(bool(st_quiet[b]))
        if cur[b] and (hit_t[b] >= 0 or T - t0[b] >= 100):
            close(b)
    later = [c for c in targets if not c[0]]
    hits = [c for c in later if 0 <= c[1] <= 100]
    stops = [c[2] for c in hits if c[2] is not None]
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    out = dict(V2_hit_within_2s_pct=pct(len(hits), len(later)), V2_targets=len(later),
               V2_median_ms=float(np.median([c[1] * 20 for c in hits])) if hits else None,
               stop_err_median_px=round(float(np.median(stops)), 3) if stops else None,
               V3_quiet_pct=pct(sum(stretches), len(stretches)), V3_stretches=len(stretches))
    if sw_flash:
        out["switch_median_at_flash"] = round(float(np.median(sw_flash)), 5)
        out["switch_median_at_rest"] = float(f"{np.median(sw_rest):.3g}")
    return out


def run(world_kind, arm, seed, updates):
    net, log, secs = train(world_kind, arm, seed, updates)
    res = bench(net, world_kind, probe=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if updates == 1500 else f"_u{updates}"
    path = OUT / f"{world_kind}_{arm}_s{seed}{tag}.json"
    path.write_text(json.dumps(dict(world=world_kind, arm=arm, seed=seed, trainable=net.trainable(),
                                    lanes=lanes_of(world_kind), updates=updates, streams=B_TRAIN, ticks=T_TRAIN,
                                    seconds=secs, torch=torch.__version__, test=res, log=log), indent=1))
    print(f"trained in {secs:.0f} s; test: {json.dumps(res)}\nwrote {path.name}", flush=True)


def digest():
    L = ["CH1 (hand_toy.py; pass_marks_ch1_circuit_hand_toy.txt): the circuit hand on a toy pointer world.",
         "V2: targets reached within 2 s. Stop: median stop error, px. V3: quiet stretches kept. Move loss: last",
         "100 updates.",
         "", f"{'world':6s} {'arm':4s} {'seed':>4s} {'updates':>7s} {'trainable':>9s} {'V2 %':>7s} {'stop px':>8s} "
             f"{'V3 %':>7s} {'reach ms':>8s} {'move loss':>9s} {'s/update':>8s}"]
    for p in sorted(OUT.glob("*_s*.json")):
        d = json.loads(p.read_text())
        t = d["test"]
        f = lambda v, w, n=2: f"{v:{w}.{n}f}" if v is not None else " " * (w - 1) + "-"  # noqa: E731
        L.append(f"{d['world']:6s} {d['arm']:4s} {d['seed']:4d} {d['updates']:7d} {d['trainable']:9,d} "
                 f"{f(t['V2_hit_within_2s_pct'], 7)} {f(t['stop_err_median_px'], 8, 3)} {f(t['V3_quiet_pct'], 7)} "
                 f"{f(t['V2_median_ms'], 8, 0)} {d['log'][-1]['move_loss']:9.4f} "
                 f"{d['seconds'] / d['updates']:8.3f}"
                 + (f"   switch: {t['switch_median_at_rest']:.1e} at rest, {t['switch_median_at_flash']:.3f} at a "
                    f"flash" if "switch_median_at_flash" in t else ""))
    (OUT / "digest.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------------------------ selftest
def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    torch.manual_seed(0)
    # 1. the teacher alone in the test loop
    for wk in WORLDS:
        r = bench(None, wk, B=100, T=1500)
        say(f"1. teacher alone, {wk}:", r["V2_hit_within_2s_pct"] == 100.0 and r["stop_err_median_px"] <= 0.5
            and r["V3_quiet_pct"] == 100.0, f"V2 {r['V2_hit_within_2s_pct']}% of {r['V2_targets']}, stop "
            f"{r['stop_err_median_px']} px, V3 {r['V3_quiet_pct']}% of {r['V3_stretches']}")
    # 2. the lanes
    w = World(256, 5, "FLASH")
    lo = hi = 0.0
    err, seen_bad, n_fl = [], 0, 0
    for t in range(600):
        x = w.lanes()
        lo, hi = min(lo, float(x.min())), max(hi, float(x.max()))
        fl = (w.flash > 0) & (w.dis == 0)
        if fl.any():
            wx, wy = x[fl, 4:4 + KX], x[fl, 4 + KX:4 + 2 * KX]
            est = np.stack([(wx * CENTRES).sum(1) / wx.sum(1), (wy * CENTRES).sum(1) / wy.sum(1)], 1)
            inside = ((w.tgt[fl] > 12) & (w.tgt[fl] < S - 12)).all(1)
            err.extend(np.abs(est - w.tgt[fl])[inside].max(1).tolist())
            n_fl += int(fl.sum())
        seen = x[:, 4 + 2 * KX] > 0
        d = np.abs(w.tgt - w.pos)
        seen_bad += int((seen & ~(w.has & (d < FOV).all(1))).sum())
        tm, tv = w.teacher()
        w.step(np.zeros(256, dtype=bool), tm, tv)
    say("2. lanes in 0-1; the bump's centre gives the target; 'seen' only within reach:",
        lo >= 0.0 and hi <= 1.0 and max(err) <= 1.0 and seen_bad == 0,
        f"range {lo:.2f}-{hi:.2f}; worst bump error {max(err):.3f} px over {len(err)} flash ticks away from the "
        f"edges ({n_fl} in all); seen wrongly {seen_bad}")
    # 3. a window in one pass equals the same ticks one at a time
    for wk in WORLDS:
        for arm in ARMS[wk][1:]:
            net = make(wk, arm, 1)
            wd = World(6, 11, wk)
            X = np.zeros((6, 40, lanes_of(wk)), dtype=np.float32)
            for t in range(40):
                X[:, t] = wd.lanes()
                tm, tv = wd.teacher()
                wd.step(np.zeros(6, dtype=bool), tm, tv)
            X = torch.from_numpy(X)
            with torch.no_grad():
                m1, v1, h1 = net(X)
                P, h = net.prepare(), net.start(6)
                ms, vs = [], []
                for t in range(40):
                    m, v, h = net.tick(X[:, t], h, P)
                    ms.append(m)
                    vs.append(v)
                dm = float((torch.stack(ms, 1) - m1).abs().max())
                dv = float((torch.stack(vs, 1) - v1).abs().max())
                dh = float((h - h1).abs().max())
                m2, v2, h2 = net(X[:, 20:], net(X[:, :20])[2])
                d2 = float((m2 - m1[:, 20:]).abs().max())
            say(f"3. {wk} {arm}: one pass equals tick by tick, and two half windows:",
                max(dm, dv, dh, d2) < 1e-4, f"(max diff move {dm:.1e}, velocity {dv:.1e}, state {dh:.1e}, "
                f"split {d2:.1e})")
    # 4. the bank
    lb, l0 = make("LIT", "LB", 1), HandCircuit("LIT", "L0", 1, width=W)
    with torch.no_grad():
        for la, lb_ in zip(list(l0.layers) + [l0.Lout], list(lb.layers) + [lb.Lout]):
            NC, NB = lb.NC, lb.NR - lb.NC
            keep = torch.cat([torch.arange(NC), torch.arange(lb.NR, lb_.d_in), lb_.d_in + torch.arange(NC),
                              lb_.d_in + torch.arange(lb.NR, lb_.d_in)])
            lb_.w_up[:, keep] = la.w_up
            lb_.w_dn[:, keep] = la.w_dn
            lb_.w_up[:, NC:lb.NR] = -60.0
            lb_.w_dn[:, NC:lb.NR] = -60.0
            for p in ("w_bias", "w_leak", "c"):
                getattr(lb_, p).copy_(getattr(la, p))
        for k in range(len(l0.gate_a)):
            lb.gate_a[k].copy_(l0.gate_a[k])
            lb.gate_b[k].copy_(l0.gate_b[k])
        X = torch.rand(4, 30, 9)
        d = float((lb(X)[0] - l0(X)[0]).abs().max())
        lev = torch.linspace(0.0, 1.0, 129)[:, None] / 0.9
        s = torch.sigmoid(lb.bank_a[:KB].float() * lev + lb.bank_b[:KB].float()).sum(1)
        lin = float(torch.corrcoef(torch.stack([s[8:121], lev[8:121, 0]]))[0, 1])
        so = torch.sigmoid(lb.bank_a[-KB:].float() * lev + lb.bank_b[-KB:].float()).sum(1)
    say("4. LB with its bank links at zero is L0; a hand bank rises steadily; an offset bank separates 0, 1, 4 px:",
        d < 1e-5 and bool((s[1:] >= s[:-1]).all()) and lin > 0.995 and float(so[4] - so[1]) > 0.5
        and float(so[1] - so[0]) > 0.3, f"(diff {d:.1e}; straightness {lin:.4f}; offset bank's sum at 0, 1, 4, "
        f"16 px: {float(so[0]):.2f}, {float(so[1]):.2f}, {float(so[4]):.2f}, {float(so[16]):.2f})")
    # 5. a hold cell keeps and takes
    net = make("FLASH", "LBH", 1)
    with torch.no_grad():
        P = net.prepare()
        x0 = torch.zeros(1, net.NC)
        x0[0, :4] = torch.tensor([0.3, 0.6, 0.7, 0.4])
        h = net.start(1)
        o = net.NC + W + WH
        h[0, 0, o:o + WH] = 0.9
        for _ in range(3000):
            _, _, h = net.tick(x0, h, P)
        drift = float((h[0, 0, o:o + WH] - 0.9).abs().max())
        sw_rest = float(net._switch(h[0][:, net.NC + W:net.NC + W + WH].float()).max())
        wd = World(1, 3, "FLASH")
        wd.pos[0], wd.tgt[0], wd.has[0], wd.flash[0] = (20.0, 20.0), (84.0, 44.0), True, FLASH_T
        h = net.start(1)
        h[0, 0, o:o + WH] = 0.5
        for _ in range(3):
            _, _, h = net.tick(torch.from_numpy(wd.lanes()), h, P)
        wrote = h[0, 0, o:o + WH].clone()
        kx, ky = int(84.0 // (S / KX)), KX + int(44.0 // (S / KX))
        far = [k for k in range(WH) if min(abs(k - kx), abs(k - ky)) > 2]
        wd.flash[0] = 0
        for _ in range(3):                                   # the switch shuts over the next tick or two
            _, _, h = net.tick(torch.from_numpy(wd.lanes()), h, P)
        cells = h[0, 0, o:o + WH].clone()
        for _ in range(100):
            wd.pos[0] += 0.6
            _, _, h = net.tick(torch.from_numpy(wd.lanes()), h, P)
        kept = float((h[0, 0, o:o + WH] - cells).abs().max())
    say("5. hold cells: 0.9 V kept for 60 s; a flash writes its own cells high and the rest low within 3 ticks; "
        "once the switch has shut, kept for 2 s while the hand moves:", drift <= 0.02
        and float(wrote[kx]) >= 0.9 * 0.7 and float(wrote[ky]) >= 0.9 * 0.7 and float(wrote[far].max()) <= 0.1
        and kept <= 0.02, f"(drift {drift:.4f} V; switch at rest {sw_rest:.1e}; own cells {float(wrote[kx]):.2f}, "
        f"{float(wrote[ky]):.2f}; far cells at most {float(wrote[far].max()):.3f}; own cells once shut "
        f"{float(cells[kx]):.2f}, {float(cells[ky]):.2f}; change in the next 2 s {kept:.4f} V)")
    # 6. trainable counts
    for wk in WORLDS:
        n = {arm: make(wk, arm, 1).trainable() for arm in ARMS[wk]}
        say(f"6. {wk} trainable counts within 10%:", max(n.values()) <= 1.1 * min(n.values()), f"{n}")
    # 7. seconds an update (the networks are thrown away)
    for wk in WORLDS:
        for arm in ARMS[wk]:
            _, _, secs = train(wk, arm, 1, updates=3, quiet=True)
            net = make(wk, arm, 1)
            world, rng = World(B_TRAIN, 1, wk), np.random.default_rng(1)
            t0 = time.perf_counter()
            collect(world, net, net.start(B_TRAIN), T_TRAIN, 0.8, 0.0, rng)
            print(f"     7. {wk} {arm}: {secs / 3:.2f} s an update with the teacher driving; a window with the "
                  f"network driving 80% of streams takes {time.perf_counter() - t0:.2f} s to collect", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "digest"])
    ap.add_argument("--world", choices=WORLDS)
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    if a.cmd == "digest":
        return digest()
    assert a.world and a.arm in ARMS[a.world], "pick --world and one of its arms"
    run(a.world, a.arm, a.seed, a.updates)


if __name__ == "__main__":
    main()
