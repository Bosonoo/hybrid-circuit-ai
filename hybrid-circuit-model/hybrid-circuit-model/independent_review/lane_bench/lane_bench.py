"""Small test bench for the owner's lane ideas (4 December 2026).

Toy-size circuits built from the project's own circuit code: model/gpu_circuit.py holds the
parameters, and the stepping functions are the champion's own, taken from
exp/exp6_circuit_native_architectures.py. Both are imported read-only; nothing is written into
the project folder (run with -B so Python leaves no cache files there either).

usage:
  python -I -B -u lane_bench.py <experiments> [--seed 1] [--updates 1500] [--hid 256] [--batch 128]
                                 [--out <folder>] [--only name,name] [--device cuda|cpu] [--quick] [--tag x]
  <experiments> is a comma list from: e1 e2 e3 e4 e5 e6 e7   (see pass_marks.txt)

One input wire per lane. A signal between 0 and 1 reaches its wire through a conductance, so the
wire's voltage follows the signal (a lane can carry a level, not only on/off). Inner points listen to
the input wires and to each other; output points listen to everything. Every score is taken at the
end of a 20 ms beat.
"""
import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
# the project folder: two levels up from this file in the repository, or set CIRCUIT_PROJECT
REPO = Path(os.environ.get("CIRCUIT_PROJECT") or HERE.parents[1])
sys.path.insert(0, str(REPO))

from model.gpu_circuit import GateCircuit, _logit  # noqa: E402  (the project's locked circuit code)
from model.circuit import K_MAX  # noqa: E402
from exp.exp6_circuit_native_architectures import CircuitNativeLM  # noqa: E402  (the champion's stepping code)

BEAT_S = 0.020


# ------------------------------------------------------------------------------------ the two networks
class CircuitNet(nn.Module):
    """Input wires -> inner points -> output points, in the project's circuit equations."""

    kind = "circuit"
    physical_fast = CircuitNativeLM.physical_fast
    one_pass_fast = CircuitNativeLM.one_pass_fast
    step_exact = CircuitNativeLM.step_exact
    rest_state = CircuitNativeLM.rest_state

    def __init__(self, n_in, n_hid, n_out, seed, dev, lit=1.0):
        super().__init__()
        N = n_in + n_hid + n_out
        self.n_in, self.n_hid, self.n_out, self.N, self.gpn, self.D = n_in, n_hid, n_out, N, 2, 2 * N
        self.gemm_dtype = torch.float32
        cap_min, cap_max = 0.002, 2.0
        self._log_span = math.log(cap_max / cap_min)
        g = torch.Generator(device=dev).manual_seed(seed)
        h0, h1 = n_in, n_in + n_hid

        mask = torch.zeros(N, self.D, device=dev, dtype=torch.float32)
        mask[h0:h1, 0:h1] = 1.0            # inner points listen to the input wires and to each other (rising gates)
        mask[h0:h1, N:N + h1] = 1.0        # ... and the falling gates of the same points
        mask[h1:, :] = 1.0                 # output points listen to everything
        self.gc = GateCircuit(N, np.tile(np.arange(N), 2), cap_min=cap_min, cap_max=cap_max,
                              weight_dtype=torch.float32).to(dev)
        self.gc.mask_up = mask
        self.gc.mask_dn = mask
        self.in_gain = nn.Parameter(torch.tensor(_logit(0.5 / K_MAX), dtype=torch.float64, device=dev))
        self.beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float64, device=dev))

        with torch.no_grad():                                   # starting values as in exp6 (cmos_multigate)
            fan_in = mask.sum(dim=1).clamp_min(1.0)
            target_p = (1.0 / (0.3 * fan_in)).clamp(1e-5, 0.5)
            row_mean = torch.log(target_p / (1.0 - target_p)).unsqueeze(1)
            wu = row_mean + torch.randn(N, self.D, generator=g, device=dev, dtype=torch.float32)
            wd = row_mean + torch.randn(N, self.D, generator=g, device=dev, dtype=torch.float32)
            in_mean = _logit(min(0.3, 0.3 / lit))               # `lit` = how many input lanes are usually on at once
            wu[:, :n_in] = in_mean + torch.randn(N, n_in, generator=g, device=dev, dtype=torch.float32)
            wd[:, :n_in] = in_mean + torch.randn(N, n_in, generator=g, device=dev, dtype=torch.float32)
            self.gc.w_up.copy_(wu)
            self.gc.w_dn.copy_(wd)

            def rnd(n=N):
                return torch.rand(n, generator=g, device=dev, dtype=torch.float64)

            gain_pos, thr_hi = 6.0 + 6.0 * rnd(), 0.45 + 0.33 * rnd()
            gain_neg, thr_lo = -(6.0 + 6.0 * rnd()), 0.22 + 0.33 * rnd()
            self.gc.a[:N].copy_(gain_pos)
            self.gc.b[:N].copy_(-gain_pos * thr_hi)
            self.gc.a[N:].copy_(gain_neg)
            self.gc.b[N:].copy_(-gain_neg * thr_lo)

            self.gc.w_bias.fill_(_logit(0.02))
            self.gc.w_leak.fill_(_logit(0.02))
            # input wires: no pull-up, a conductance of 0.5 to ground, and the signal pushed in with gain 0.5,
            # which is the same as the signal's voltage arriving through a conductance of 0.5
            self.gc.w_bias[:n_in].fill_(-12.0)
            self.gc.w_leak[:n_in].fill_(0.0)

            C_t = torch.empty(N, device=dev, dtype=torch.float64)
            C_t[:n_in] = 0.0025
            C_t[h0:h1] = torch.exp(math.log(0.003) + rnd(n_hid) * math.log(1.8 / 0.003))   # 3 ms to 1.8 s
            C_t[h1:] = 0.012
            u = (torch.log(C_t.clamp(cap_min * 1.02, cap_max * 0.98) / cap_min) / self._log_span).clamp(1e-5, 1.0 - 1e-5)
            self.gc.c.copy_(torch.log(u / (1.0 - u)))

        self.links = int(2 * mask.sum().item() + 2 * N)
        self.rest = None
        self.P = self.k = self.bt = None

    def groups(self):                                           # learning rates as in exp6
        return [dict(params=[self.gc.w_up, self.gc.w_dn], lr=0.02),
                dict(params=[self.gc.a, self.gc.b, self.gc.c], lr=0.01),
                dict(params=[self.gc.w_bias, self.gc.w_leak, self.in_gain, self.beta], lr=0.02)]

    def prepare(self):
        self.P = self.physical_fast(state_dtype=torch.float32)
        self.k = (K_MAX * torch.sigmoid(self.in_gain)).to(torch.float32)
        self.bt = self.beta.to(torch.float32)

    def refresh_rest(self):
        self.rest = self.rest_state(1)

    def start(self, B):
        return self.rest.expand(B, -1)

    def beat(self, v, x, n_sub):
        """One 20 ms beat. x: (B, n_in) held for the whole beat, or (B, S, n_in) given step by step."""
        dt = BEAT_S / n_sub
        pad = (0, self.N - self.n_in)
        if x.dim() == 2:
            I = F.pad(self.k * x, pad)
            for _ in range(n_sub):
                v = self.step_exact(self.P, v, I, dt)
            return v
        assert x.shape[1] == n_sub
        for s in range(n_sub):
            v = self.step_exact(self.P, v, F.pad(self.k * x[:, s], pad), dt)
        return v

    def out(self, v):
        return v[:, -self.n_out:]

    def to_logits(self, raw):
        return self.bt * raw

    def to_dials(self, raw):
        return raw

    def size(self):
        return self.links


class GRUNet(nn.Module):
    """The standard-network ceiling: a GRU fed the same raw signals."""

    kind = "gru"

    def __init__(self, n_in, n_hid, n_out, seed, dev):
        super().__init__()
        torch.manual_seed(10_000 + seed)
        self.cell = nn.GRUCell(n_in, n_hid)
        self.head = nn.Linear(n_hid, n_out)
        self.n_hid = n_hid
        self.to(dev)

    def groups(self):
        return [dict(params=list(self.parameters()), lr=3e-3)]

    def prepare(self):
        pass

    def refresh_rest(self):
        pass

    def start(self, B):
        return torch.zeros(B, self.n_hid, device=self.head.weight.device)

    def beat(self, h, x, n_sub):
        if x.dim() == 2:
            return self.cell(x, h)                              # one step per beat when the signal is steady
        for s in range(x.shape[1]):
            h = self.cell(x[:, s], h)
        return h

    def out(self, h):
        return self.head(h)

    def to_logits(self, raw):
        return raw

    def to_dials(self, raw):
        return torch.sigmoid(raw)

    def size(self):
        return sum(p.numel() for p in self.parameters())


def substeps(net, task, pick=None):
    """Steps per beat: the circuit trains on a mix of 2 and 4 (as exp6 does) and is scored at 4."""
    if task.S > 1:
        return task.S
    if net.kind == "gru":
        return 1
    return 4 if pick is None else (2, 4)[int(pick)]


def forward_open(net, x, n_sub):
    """x: (B, T, S, n_in). Returns the raw outputs at the end of every beat, (B, T, n_out)."""
    net.prepare()
    B, T, S, _ = x.shape
    st = net.start(B)
    outs = []
    for t in range(T):
        st = net.beat(st, x[:, t, 0] if S == 1 else x[:, t], n_sub)
        outs.append(net.out(st))
    return torch.stack(outs, 1)


# ------------------------------------------------------------------------------------ words kept out of training
_MULT = torch.tensor([0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1, 0xD3A2646C,
                      0xFD7046C5, 0xB55A4F09, 0x7FB5D329, 0x3C6EF372, 0xA54FF53A, 0x510E527F], dtype=torch.int64)


def held_out(words, lengths):
    """True for the one word in five (of 2 symbols or more) that training never shows."""
    n_max = words.shape[1]
    used = torch.arange(n_max, device=words.device)[None, :] < lengths[:, None]
    h = (((words + 1) * _MULT[:n_max].to(words.device)) * used).sum(1) + lengths * 0x2545F491
    h = h & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 0x5BD1E995) & 0x7FFFFFFF
    h = h ^ (h >> 15)
    return (h % 5 == 0) & (lengths >= 2)


def sample_words(B, K, lens, gen, dev, held):
    """held: True = only kept-out words, False = only training words, None = any word."""
    n_max = max(lens)
    lens_t = torch.tensor(lens, device=dev)
    lengths = lens_t[torch.randint(len(lens), (B,), generator=gen, device=dev)]
    words = torch.randint(K, (B, n_max), generator=gen, device=dev)
    if held is not None:
        for _ in range(400):
            bad = held_out(words, lengths) != held
            nb = int(bad.sum())
            if nb == 0:
                break
            words[bad] = torch.randint(K, (nb, n_max), generator=gen, device=dev)
        else:
            raise RuntimeError("could not fill the batch with the requested kind of word")
    used = torch.arange(n_max, device=dev)[None, :] < lengths[:, None]
    return words * used, lengths


# ------------------------------------------------------------------------------------ copy-typing tasks
class CopyTask:
    """A word arrives one symbol per beat, then a 'your turn' lane goes high and the word must be typed back."""

    def __init__(self, K, lens, dev, enc="labelled", out="labelled", S=1, port_p=1.0, mark_len=None,
                 extra_lens=(), W=10):
        self.K, self.lens, self.dev, self.enc, self.out, self.S = K, list(lens), dev, enc, out, S
        self.port_p, self.mark_len, self.extra_lens, self.W = port_p, mark_len or max(lens), tuple(extra_lens), W
        self.nb = int(math.ceil(math.log2(K + 1)))
        self.sym_lanes = dict(labelled=K, binary=self.nb, level=1, pulse=1, both=K + 1)[enc]
        self.n_in = self.sym_lanes + 1                           # + the 'your turn' lane
        self.n_out = dict(labelled=K, dials=2, ctc=K + 1)[out]
        self.L = int(round(math.sqrt(K))) if out == "dials" else 0
        if out == "dials":
            assert self.L * self.L == K
        if enc in ("pulse", "both"):
            assert S % K == 0, "the pulse code needs one step per symbol value"
        self.lit = 1.0

    # ---- signals
    def encode(self, sym, in_word, port_on, general_on):
        B, T = sym.shape
        S, K, dev = self.S, self.K, self.dev
        on = in_word.float()

        def labelled():
            return (F.one_hot(sym, K).float() * on[..., None])[:, :, None, :].expand(B, T, S, K)

        def pulse():                                            # high for (symbol + 1) of the beat's S steps, then low
            width = (sym + 1) * (S // K)
            high = torch.arange(S, device=dev)[None, None, :] < width[..., None]
            return (high.float() * on[..., None])[..., None]

        if self.enc == "labelled":
            return labelled()
        if self.enc == "binary":                                # symbol + 1 written in binary, so silence is 0000
            bits = (((sym + 1)[..., None] >> torch.arange(self.nb, device=dev)) & 1).float() * on[..., None]
            return bits[:, :, None, :].expand(B, T, S, self.nb)
        if self.enc == "level":                                 # one lane, level (symbol + 1) / K
            return (((sym + 1).float() / K) * on)[:, :, None, None].expand(B, T, S, 1)
        if self.enc == "pulse":
            return pulse()
        if self.enc == "both":                                  # per-symbol lanes (the port) + a squeezed copy on one lane
            return torch.cat([labelled() * port_on[:, None, None, None], pulse() * general_on], -1)
        raise ValueError(self.enc)

    def batch(self, B, gen, lens, held, port_p=1.0, general_on=1.0):
        dev = self.dev
        words, lengths = sample_words(B, self.K, lens, gen, dev, held)
        n_max = words.shape[1]
        ctc = self.out == "ctc"
        T = n_max + self.W if ctc else 2 * n_max
        t = torch.arange(T, device=dev)[None, :]
        n = lengths[:, None]
        sym = F.pad(words, (0, T - n_max))
        port_on = (torch.rand(B, generator=gen, device=dev) < port_p).float()
        lanes = self.encode(sym, t < n, port_on, general_on)
        turn = (t >= n) & (t < n + (self.W if ctc else n))
        x = torch.cat([lanes, turn[:, :, None, None].float().expand(B, T, self.S, 1)], -1)
        tgt = torch.gather(words, 1, (t - n).clamp(0, n_max - 1))
        return dict(x=x, words=words, lengths=lengths, tgt=tgt, ans=(t >= n) & (t < 2 * n))

    # ---- loss and what the typing function reads
    def window(self, logits, b):
        idx = b["lengths"][:, None] + torch.arange(self.W, device=self.dev)[None, :]
        return torch.gather(logits, 1, idx[..., None].expand(-1, -1, logits.shape[-1]))

    def loss(self, net, raw, b):
        if self.out == "labelled":
            return F.cross_entropy(net.to_logits(raw)[b["ans"]], b["tgt"][b["ans"]])
        if self.out == "dials":                                 # move each dial to the middle of the wanted level
            L = self.L
            centre = (torch.stack([b["tgt"] // L, b["tgt"] % L], -1).float() + 0.5) / L
            return ((((net.to_dials(raw) - centre) * L)[b["ans"]]) ** 2).mean()
        win = F.log_softmax(self.window(net.to_logits(raw), b), -1)          # (B, W, K + 1); class 0 = no press
        B = win.shape[0]
        return F.ctc_loss(win.transpose(0, 1), b["words"] + 1, torch.full((B,), self.W, dtype=torch.long),
                          b["lengths"].cpu(), blank=0, reduction="mean", zero_infinity=True)

    def score(self, net, raw, b):
        """Returns (word right? per row, symbols right, symbols asked, extra facts)."""
        ans, tgt = b["ans"], b["tgt"]
        if self.out == "ctc":
            win = self.window(net.to_logits(raw), b).argmax(-1).cpu().numpy()
            words, lengths = b["words"].cpu().numpy(), b["lengths"].cpu().numpy()
            ok, right, asked, first, gaps, counts = [], 0, 0, [], [], []
            for i in range(win.shape[0]):
                typed, when, prev = [], [], 0
                for t, c in enumerate(win[i]):
                    if c != 0 and c != prev:                    # a press: a new symbol after 'no press' or another symbol
                        typed.append(int(c) - 1)
                        when.append(t)
                    prev = c
                want = words[i, :lengths[i]].tolist()
                ok.append(typed == want)
                right += sum(1 for p, q in zip(typed, want) if p == q)
                asked += len(want)
                counts.append(len(typed))
                if when:
                    first.append(when[0])
                    gaps += list(np.diff(when))
            extra = dict(mean_presses=float(np.mean(counts)),
                         first_press_beat=float(np.mean(first)) if first else None,
                         beats_between_presses=float(np.mean(gaps)) if gaps else None)
            return torch.tensor(ok), right, asked, extra
        if self.out == "labelled":
            pred = net.to_logits(raw).argmax(-1)
        else:                                                   # the typing function: nearest level on each dial
            idx = (net.to_dials(raw) * self.L).floor().clamp(0, self.L - 1).long()
            pred = idx[..., 0] * self.L + idx[..., 1]
        good = (pred == tgt) & ans
        return (good | ~ans).all(1), int(good.sum()), int(ans.sum()), {}

    # ---- training and testing
    def train_loss(self, net, B, gen, n_sub):
        b = self.batch(B, gen, self.lens, held=False, port_p=self.port_p)
        return self.loss(net, forward_open(net, b["x"], n_sub), b)

    @torch.no_grad()
    def test(self, net, length, n, n_sub=None, port_p=1.0, general_on=1.0):
        gen = torch.Generator(device=self.dev).manual_seed(424242 + 97 * length)
        held = True if (length >= 2 and length in self.lens) else None      # lengths never trained on are all unseen
        b = self.batch(n, gen, [length], held, port_p=port_p, general_on=general_on)
        raw = forward_open(net, b["x"], substeps(net, self) if n_sub is None else n_sub)
        ok, right, asked, extra = self.score(net, raw, b)
        return dict(words_right_pct=round(100.0 * float(ok.float().mean()), 2),
                    symbols_right_pct=round(100.0 * right / max(1, asked), 2), n=n, **extra)

    def views(self):
        """The ways the input can be presented at test time (only the general-lane task has more than one)."""
        if self.enc != "both":
            return {"": dict()}
        return {"port_off": dict(port_p=0.0), "both_on": dict(port_p=1.0), "general_off": dict(port_p=1.0, general_on=0.0)}

    def quick_eval(self, net, n=256):
        out = {}
        for name, kw in self.views().items():
            r = self.test(net, self.mark_len, n, **kw)
            pre = f"{name}_" if name else ""
            out[pre + "words_right_pct"] = r["words_right_pct"]
            out[pre + "symbols_right_pct"] = r["symbols_right_pct"]
        return out

    def final_eval(self, net, n=512):
        out = {}
        for name, kw in self.views().items():
            res = {str(L): self.test(net, L, n, **kw) for L in list(self.lens) + list(self.extra_lens)}
            pool = [res[str(L)] for L in self.lens if L >= 2]
            res["pooled_symbols_right_pct_unseen_words"] = round(float(np.mean([p["symbols_right_pct"] for p in pool])), 2)
            if net.kind == "circuit" and self.S == 1:           # same test with 8 steps per beat instead of 4
                res["at_8_steps_per_beat"] = self.test(net, self.mark_len, n, n_sub=8, **kw)
            out[name or "test"] = res
        return out


# ------------------------------------------------------------------------------------ pointer tasks
_HELD_CELLS = np.sort(np.random.default_rng(2026).choice(64, 12, replace=False))


def render(pos, sigma, G):
    """A soft dot at pos (B, 2) on a G x G brightness grid, flattened to (B, G * G)."""
    ax = torch.arange(G, device=pos.device, dtype=pos.dtype)
    gx = torch.exp(-((ax[None, :] - pos[:, 0:1]) ** 2) / (2.0 * sigma * sigma))
    gy = torch.exp(-((ax[None, :] - pos[:, 1:2]) ** 2) / (2.0 * sigma * sigma))
    return (gx[:, :, None] * gy[:, None, :]).reshape(pos.shape[0], G * G)


class PointerTask:
    """Raw pixels in, two dials out. The dials set the pointer's speed; the pointer's own dot is fed back in."""

    S = 1

    def __init__(self, named, dev, G=8, T=12, vmax=2.0):
        self.named, self.dev, self.G, self.T, self.vmax = named, dev, G, T, vmax
        self.n_in = 2 * G * G + (2 if named else 0)
        self.n_out = 2
        self.lit = 8.0
        held = torch.as_tensor(_HELD_CELLS, device=dev)
        every = torch.arange(G * G, device=dev)
        self.cells = {True: held, False: every[~torch.isin(every, held)]}
        self.radius = 1.0 if named else 0.75

    def place(self, B, gen, held):
        cells = self.cells[held]
        c = cells[torch.randint(len(cells), (B,), generator=gen, device=self.dev)]
        p = torch.stack([c // self.G, c % self.G], 1).float()
        p = p + (torch.rand(B, 2, generator=gen, device=self.dev) - 0.5) * 0.6
        return p.clamp(0.0, self.G - 1.0)

    def sample(self, B, gen, held):
        goal = self.place(B, gen, held)
        start = torch.rand(B, 2, generator=gen, device=self.dev) * (self.G - 1)
        b = dict(goal=goal, start=start)
        if not self.named:
            b["img"] = render(goal, 0.7, self.G)
            return b
        other = self.place(B, gen, False)                       # the second target, at least 3 cells away
        for _ in range(200):
            close = ((other - goal) ** 2).sum(1) < 9.0
            if not close.any():
                break
            other = torch.where(close[:, None], self.place(B, gen, False), other)
        which = torch.randint(2, (B,), generator=gen, device=self.dev)       # 0: "the big one", 1: "the small one"
        named_big = which[:, None] == 0
        big, small = torch.where(named_big, goal, other), torch.where(named_big, other, goal)
        b["img"] = (render(big, 1.1, self.G) + render(small, 0.5, self.G)).clamp(max=1.0)
        text = torch.zeros(B, self.T, 2, device=self.dev)
        text[:, :2, :] = F.one_hot(which, 2).float()[:, None, :]             # the instruction, first two beats only
        b.update(other=other, text=text, which=which)
        return b

    def roll(self, net, b, n_sub, controller=None):
        net.prepare()
        p = b["start"]
        st = net.start(p.shape[0])
        path = []
        for t in range(self.T):
            if controller is None:
                parts = [b["img"], render(p, 0.7, self.G)]
                if self.named:
                    parts.append(b["text"][:, t])
                st = net.beat(st, torch.cat(parts, 1), n_sub)
                d = net.to_dials(net.out(st))
            else:
                d = controller(p, b)
            p = (p + self.vmax * (2.0 * d - 1.0)).clamp(0.0, self.G - 1.0)
            path.append(p)
        return torch.stack(path, 1)

    def train_loss(self, net, B, gen, n_sub):
        b = self.sample(B, gen, held=False)
        path = self.roll(net, b, n_sub)
        d2 = ((path - b["goal"][:, None, :]) ** 2).sum(-1)
        w = torch.linspace(0.25, 1.0, self.T, device=self.dev)               # later beats count more
        return (d2 * w).mean() / 10.0

    def judge(self, b, end):
        dist = ((end - b["goal"]) ** 2).sum(1).sqrt()
        out = dict(mean_end_distance_cells=round(float(dist.mean()), 3))
        if self.named:
            d_other = ((end - b["other"]) ** 2).sum(1).sqrt()
            ok = (dist <= self.radius) & (dist < d_other)
            out["on_named_target_pct"] = round(100.0 * float(ok.float().mean()), 2)
            out["on_the_other_target_pct"] = round(100.0 * float(((d_other <= self.radius) & (d_other < dist)).float().mean()), 2)
            for i, word in enumerate(("big", "small")):
                out[f"on_named_when_told_{word}_pct"] = round(100.0 * float(ok[b["which"] == i].float().mean()), 2)
            return out, ok
        ok = dist <= self.radius
        out["on_target_pct"] = round(100.0 * float(ok.float().mean()), 2)
        return out, ok

    @torch.no_grad()
    def test(self, net, n, held=True, n_sub=None, examples=0):
        gen = torch.Generator(device=self.dev).manual_seed(515151 + (1 if held else 0))
        b = self.sample(n, gen, held)
        path = self.roll(net, b, substeps(net, self) if n_sub is None else n_sub)
        out, _ = self.judge(b, path[:, -1])
        out["n"] = n
        still, _ = self.judge(b, b["start"])                                 # floor: the pointer never moves
        out["floor_not_moving_pct"] = still["on_named_target_pct" if self.named else "on_target_pct"]
        hand = self.roll(net, b, 1, controller=lambda p, bb: 0.5 + ((bb["goal"] - p) / (2.0 * self.vmax)).clamp(-0.5, 0.5))
        told, _ = self.judge(b, hand[:, -1])                                 # a hand-written controller that is told the goal
        out["hand_written_controller_pct"] = told["on_named_target_pct" if self.named else "on_target_pct"]
        if examples:
            out["examples"] = [dict(start=[round(float(q), 2) for q in b["start"][i]],
                                    goal=[round(float(q), 2) for q in b["goal"][i]],
                                    path=[[round(float(q), 2) for q in step] for step in path[i]])
                               for i in range(examples)]
        return out

    def quick_eval(self, net, n=256):
        r = self.test(net, n)
        key = "on_named_target_pct" if self.named else "on_target_pct"
        return {key: r[key], "mean_end_distance_cells": r["mean_end_distance_cells"]}

    def final_eval(self, net, n=1024):
        out = dict(unseen_cells=self.test(net, n, held=True, examples=3), seen_cells=self.test(net, n, held=False))
        if net.kind == "circuit":
            out["unseen_cells_at_8_steps_per_beat"] = self.test(net, n, held=True, n_sub=8)
        return out


# ------------------------------------------------------------------------------------ training
def train(net, task, updates, batch, seed, say, eval_every=100):
    gen = torch.Generator(device=task.dev).manual_seed(1000 + seed)
    pick = np.random.default_rng(seed).integers(0, 2, updates + 1)
    opt = torch.optim.Adam([dict(g, base_lr=g["lr"]) for g in net.groups()])
    curve, recent, t0 = [], collections.deque(maxlen=25), time.perf_counter()
    for u in range(updates):
        frac = u / max(1, updates)
        decay = 1.0 if frac < 0.8 else 0.5 * (1.0 + math.cos(math.pi * (frac - 0.8) / 0.2))
        for grp in opt.param_groups:
            grp["lr"] = grp["base_lr"] * (0.1 + 0.9 * decay)
        if u % 10 == 0:
            net.refresh_rest()
        opt.zero_grad(set_to_none=True)
        loss = task.train_loss(net, batch, gen, substeps(net, task, pick[u]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        recent.append(float(loss.item()))
        if (u + 1) % eval_every == 0 or u + 1 == updates:
            net.refresh_rest()
            m = task.quick_eval(net)
            curve.append(dict(update=u + 1, loss=round(float(np.mean(recent)), 4), **m))
            say(f"    upd {u + 1:5d}/{updates} loss={np.mean(recent):.4f} {m} | {time.perf_counter() - t0:.0f}s")
    return curve, time.perf_counter() - t0


def conditions(exp, dev):
    """(name, kind of network, task maker) for every run of an experiment."""
    both = ("circuit", "gru")
    if exp == "e1":
        return [(k, k, lambda: CopyTask(16, range(1, 7), dev, mark_len=4, extra_lens=(8, 10))) for k in both]
    if exp == "e2":
        return [(f"{enc}/{k}", k, lambda enc=enc: CopyTask(8, range(1, 5), dev, enc=enc, S=8, mark_len=3))
                for enc in ("labelled", "binary", "level", "pulse") for k in both]
    if exp == "e3":
        specs = [("labelled16", 16, "labelled", range(1, 5)), ("dials4x4", 16, "dials", range(1, 5)),
                 ("labelled64", 64, "labelled", range(1, 3)), ("dials8x8", 64, "dials", range(1, 3))]
        return [(f"{name}/{k}", k, lambda K=K, out=out, lens=lens: CopyTask(K, lens, dev, out=out))
                for name, K, out, lens in specs for k in both]
    if exp == "e4":
        return [(k, k, lambda: CopyTask(16, range(1, 5), dev, out="ctc", W=10)) for k in both]
    if exp == "e5":
        return [(f"{name}/{k}", k, lambda p=p: CopyTask(8, range(1, 5), dev, enc="both", S=8, port_p=p, mark_len=3))
                for name, p in (("both_always", 1.0), ("port_dropout", 0.5), ("general_only", 0.0)) for k in both]
    if exp == "e6":
        return [(k, k, lambda: PointerTask(False, dev)) for k in both]
    if exp == "e7":
        return [(k, k, lambda: PointerTask(True, dev)) for k in both]
    raise ValueError(exp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.quick:
        a.updates, a.hid, a.batch = 20, 48, 32
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    only = [o for o in a.only.split(",") if o]

    def say(msg):
        print(msg, flush=True)

    for exp in a.exps.split(","):
        path = out_dir / f"{exp}_s{a.seed}{a.tag}.json"
        res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(
            experiment=exp, seed=a.seed, updates=a.updates, batch=a.batch, inner_points=a.hid, runs={})
        for name, kind, make in conditions(exp, a.device):
            if only and not any(o in name for o in only):
                continue
            torch.manual_seed(a.seed)
            task = make()
            net = (CircuitNet(task.n_in, a.hid, task.n_out, a.seed, a.device, lit=task.lit) if kind == "circuit"
                   else GRUNet(task.n_in, a.hid, task.n_out, a.seed, a.device))
            say(f"[{exp} {name} s{a.seed}] lanes in {task.n_in}, out {task.n_out}, size {net.size():,}")
            curve, secs = train(net, task, a.updates, a.batch, a.seed, say, eval_every=10 if a.quick else 100)
            net.refresh_rest()
            final = task.final_eval(net, n=64) if a.quick else task.final_eval(net)
            res["runs"][name] = dict(network=kind, size=net.size(), lanes_in=task.n_in, lanes_out=task.n_out,
                                     seconds=round(secs, 1), updates=a.updates, curve=curve, final=final)
            path.write_text(json.dumps(res, indent=1), encoding="utf-8")
            say(f"  => [{exp} {name} s{a.seed}] {secs:.0f}s final: {json.dumps(final)[:900]}")
    say("exit=0")


if __name__ == "__main__":
    main()
