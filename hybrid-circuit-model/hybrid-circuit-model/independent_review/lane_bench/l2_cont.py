#!/usr/bin/env python3
"""L2c: the layered two-gate circuit in continuous time (14 December 2026).

Written by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_l2c_continuous.txt.

  python -I -B -u l2_cont.py check                  # selftest; nothing trains unless it passes
  python -I -B -u l2_cont.py train --seed 1         # layered.py's L2 recipe and tests, then the time tests
  python -I -B -u l2_cont.py digest

What changes from L2 (layered.LayeredCircuitNet, arm "L2"), and nothing else:
 1. A silence is crossed in G = 4 substeps: the first 20 ms, each next one r times longer, r chosen so the four sum
    to the gap (gaps of G characters or fewer split evenly). Each substep is layered.py's exact update with its
    inputs held at their midpoint values, and no input current: the voltages keep relaxing through the silence.
    Training (all at once) and every test (one character at a time) use the same substeps.
 2. No elapsed-time input (L2-dt's is not used).
 3. Capacitances may reach CAP_HI = 2,000 (L2: 2). A quarter of the nodes in layers 1-4 start slow (log-uniform from
    about 2.8 to 1,400); the rest start as L2's do. The output layer is unchanged. No new parameters.
 4. In training only, half of the silences in the data (20 ms to 1 s) are stretched to a gap drawn log-uniformly
    from 1 s to 30 minutes. Held-out bits (measured without gradients) see the data's own silences.
 Recall lanes get no input during a silence.
Networks: layered_<stage>_cont_L2_s<seed>.pt beside L2's; results: results/l2_cont/.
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
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402  (puts the project on the path)
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
import timing as tm  # noqa: E402
import layered as ly  # noqa: E402
import l2_dt as l2  # noqa: E402  (compress, conversation marks, PAUSES; imported unchanged)
from lang.chars import load_text, split_text  # noqa: E402
from model.circuit import K_MAX  # noqa: E402

OUT = HERE / "results" / "l2_cont"
TAG = "cont_"
_Base = ly.LayeredCircuitNet          # the original class, kept before train() points layered.py at L2c
G = 4                                  # substeps per silence
FIRST = talk.CHAR_S                    # the first substep of a longer silence: 20 ms
CAP_LO, CAP_OLD, CAP_HI = 0.002, 2.0, 2000.0
SLOW_SHARE = 0.25
STRETCH_SHARE = 0.5
LONG_LO, LONG_HI = 50, 30 * 60 * 50    # 1 s to 30 minutes, in 20 ms characters
PAUSES = l2.PAUSES
SEC, MINUTE = 50, 3000
PRED = dict(LC1=55, LC2=50, LC3=35, LC4=75)


def silence_steps(k):
    """Durations in seconds (float64, shape k.shape + (G,)) of the G substeps that cross a silence of k characters:
    the first FIRST, each next one r times longer with r chosen so they sum to the gap; k <= G splits evenly;
    k = 0 gives zeros."""
    k = k.to(torch.float64)
    gap = k * talk.CHAR_S
    even = k <= G
    target = torch.where(even, torch.full_like(k, G + 1.0), k)       # sum of r**j over j < G, in units of FIRST
    lo, hi = torch.zeros_like(k), torch.full_like(k, 30.0)          # log r
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        s = torch.where(mid < 1e-12, torch.full_like(mid, float(G)), torch.expm1(G * mid) / torch.expm1(mid))
        big = s > target
        hi = torch.where(big, mid, hi)
        lo = torch.where(big, lo, mid)
    r = torch.exp(0.5 * (lo + hi))
    j = torch.arange(G, dtype=torch.float64, device=k.device)
    d = FIRST * r[..., None] ** j
    d = d * (gap / d.sum(-1).clamp_min(1e-300))[..., None]           # exactly the gap
    return torch.where(even[..., None], (gap / G)[..., None].expand_as(d), d)


def layout(k, S, dt_char):
    """Where each character's substeps sit when every silence takes G substeps and every character S.
    Returns N, per-substep durations (B, N) in seconds, the character of each substep (-1 in a silence or padding),
    and for each character the index of the state just before and just after its own S substeps."""
    B, T = k.shape
    dev = k.device
    has = k > 0
    nsil = has.long() * G
    cnt = nsil + S
    start = torch.cumsum(cnt, 1) - cnt
    N = int(cnt.sum(1).max())
    pos_s = start + nsil
    pos_e = pos_s + S
    dts = torch.zeros(B, N, dtype=torch.float64, device=dev)
    char_of = torch.full((B, N), -1, dtype=torch.long, device=dev)
    s_idx = (pos_s[..., None] + torch.arange(S, device=dev)).reshape(B, -1)
    char_of.scatter_(1, s_idx, torch.arange(T, device=dev)[None, :, None].expand(B, T, S).reshape(B, -1))
    dts.scatter_(1, s_idx, torch.full((B, T * S), float(dt_char), dtype=torch.float64, device=dev))
    if bool(has.any()):
        d = silence_steps(k)                                           # (B, T, G)
        g_idx = start[..., None] + torch.arange(G, device=dev)
        msk = has[..., None].expand(B, T, G)
        rows = torch.arange(B, device=dev)[:, None, None].expand(B, T, G)
        dts[rows[msk], g_idx[msk]] = d[msk]
    return N, dts, char_of, pos_s, pos_e


def stretch(k, rng):
    """Half of the silences (k > 0) stretched to a gap drawn log-uniformly from LONG_LO to LONG_HI characters."""
    kn = k.cpu().numpy().copy()
    pick = (kn > 0) & (rng.random(kn.shape) < STRETCH_SHARE)
    n = int(pick.sum())
    if n:
        kn[pick] = np.round(np.exp(rng.uniform(math.log(LONG_LO), math.log(LONG_HI), n))).astype(np.int64)
    return torch.from_numpy(kn).to(k.device)


class LayeredContNet(_Base):
    """layered.py's L2, run in continuous time through silences, with a slow quarter of nodes."""

    def __init__(self, V, seed, dev, width=None, matmul_dtype=None):
        super().__init__("L2", V, seed, dev, width=width, matmul_dtype=matmul_dtype)
        span_old, span_new = math.log(CAP_OLD / CAP_LO), math.log(CAP_HI / CAP_LO)
        for li, layer in enumerate((self.L1, self.L2, self.L3, self.L4)):
            g = torch.Generator(device="cpu").manual_seed(seed * 1009 + 17 + li)
            n = layer.width
            u = torch.rand(n, generator=g, dtype=torch.float64) * 0.9 + 0.05
            slow = torch.zeros(n, dtype=torch.bool)
            slow[torch.randperm(n, generator=g)[: int(round(SLOW_SHARE * n))]] = True
            frac = torch.where(slow, (span_old + u * (span_new - span_old)) / span_new, u * span_old / span_new)
            layer.cap_hi, layer.log_span = CAP_HI, span_new
            with torch.no_grad():
                layer.c.copy_(torch.log(frac / (1.0 - frac)).to(layer.c.device))
            layer.register_buffer("slow", slow.to(layer.c.device))
        self.gap_rng = np.random.default_rng(seed + 4242)

    # ---- all at once (training)
    def seq_forward_cont(self, xc, k_sil, S, dt, dtype=torch.float32, use_ckpt=False):
        B, T = xc.shape
        dev = xc.device
        N, dts64, co, pos_s, pos_e = layout(k_sil, S, dt)
        dts = dts64.to(dtype)[..., None]                                # (B, N, 1)
        on = co >= 0
        co0 = co.clamp(min=0)
        W, nn_ = self.W, rm.N_NOTE
        v0_in, v0_1, v0_2, v0_3, v0_lane, v0_4, v0_out = self._rest_blocks(B, dtype, dev)

        k_in = (K_MAX * torch.sigmoid(self.in_gain)).to(dtype)
        ch_sub = xc.gather(1, co0)
        I_in = F.one_hot(ch_sub.clamp(min=0), self.V).to(dtype) * (k_in * on.to(dtype))[..., None]
        g_in, C_in = self._cap_rc(self.c_in, self.w_leak_in, dtype)
        v_in = self._rc_scan(I_in, v0_in, g_in, C_in, dts)
        m_in = 0.5 * (v_in[:, :-1] + v_in[:, 1:])

        def run_layer(layer, vm_list, bids, v0):
            s_mid = self._gate_signal(vm_list, bids, dtype)
            return layer.forward_scan(s_mid, v0, dts, dtype=dtype, matmul_dtype=self.matmul_dtype)

        v_1 = (checkpoint(lambda a: run_layer(self.L1, [a], [0], v0_1), m_in, use_reentrant=False) if use_ckpt
               else run_layer(self.L1, [m_in], [0], v0_1))
        m_1 = 0.5 * (v_1[:, :-1] + v_1[:, 1:])
        v_2 = (checkpoint(lambda a, b: run_layer(self.L2, [a, b], [0, 1], v0_2), m_in, m_1, use_reentrant=False)
               if use_ckpt else run_layer(self.L2, [m_in, m_1], [0, 1], v0_2))
        m_2 = 0.5 * (v_2[:, :-1] + v_2[:, 1:])
        v_3 = (checkpoint(lambda a, b, c: run_layer(self.L3, [a, b, c], [0, 1, 2], v0_3), m_in, m_1, m_2,
                          use_reentrant=False)
               if use_ckpt else run_layer(self.L3, [m_in, m_1, m_2], [0, 1, 2], v0_3))
        m_3 = 0.5 * (v_3[:, :-1] + v_3[:, 1:])

        v3_before = v_3.gather(1, pos_s[..., None].expand(B, T, W))
        v3_after = v_3.gather(1, pos_e[..., None].expand(B, T, W))
        keys = rm.q8(v3_after[:, :, :nn_])
        vals = rm.q8(v3_after[:, :, nn_:2 * nn_])
        q_rec = v3_before[:, :, 2 * nn_:3 * nn_]

        heard = xc >= 0
        c_after = heard.long().cumsum(1)
        c_before = c_after - heard.long()
        t_idx = torch.arange(T, device=dev)
        use_rec = (heard[:, None, :] & (t_idx[None, None, :] < t_idx[None, :, None])
                   & ((c_before[:, :, None] - c_after[:, None, :]) < rm.NOTES))
        sharp_r = self.log_sharp.exp().to(dtype)
        sc_r = sharp_r * torch.einsum("btd,bid->bti", q_rec - 0.5, keys - 0.5)
        sc_r = sc_r.masked_fill(~use_rec, float("-inf"))
        sc_r = torch.cat([torch.zeros_like(sc_r[:, :, :1]), sc_r], dim=2)
        w_r = torch.softmax(sc_r, dim=-1)[:, :, 1:]
        rec = torch.bmm(w_r, vals)

        lane_k = (K_MAX * torch.sigmoid(self.lane_gain)).to(dtype)
        I_lane = (rec * lane_k).gather(1, co0[..., None].expand(B, N, nn_)) * on.to(dtype)[..., None]
        g_ln, C_ln = self._cap_rc(self.c_lane, self.w_leak_lane, dtype)
        v_lane = self._rc_scan(I_lane, v0_lane, g_ln, C_ln, dts)
        m_lane = 0.5 * (v_lane[:, :-1] + v_lane[:, 1:])

        v_4 = (checkpoint(lambda a, b, c, d, e: run_layer(self.L4, [a, b, c, d, e], [0, 1, 2, 3, 4], v0_4),
                          m_in, m_1, m_2, m_3, m_lane, use_reentrant=False)
               if use_ckpt else run_layer(self.L4, [m_in, m_1, m_2, m_3, m_lane], [0, 1, 2, 3, 4], v0_4))
        m_4 = 0.5 * (v_4[:, :-1] + v_4[:, 1:])
        v_out = (checkpoint(lambda a, b, c, d, e, f: run_layer(self.Lout, [a, b, c, d, e, f], [0, 1, 2, 3, 4, 5],
                                                                v0_out),
                            m_in, m_1, m_2, m_3, m_lane, m_4, use_reentrant=False)
                 if use_ckpt else run_layer(self.Lout, [m_in, m_1, m_2, m_3, m_lane, m_4], [0, 1, 2, 3, 4, 5], v0_out))
        vout_after = v_out.gather(1, pos_e[..., None].expand(B, T, self.V))

        v4_after = v_4.gather(1, pos_e[..., None].expand(B, T, W))
        q_cp = v4_after[:, :, :nn_]
        at = torch.where(heard, t_idx[None].expand(B, T), torch.full_like(xc, T))
        nxt_at = torch.cat([at[:, 1:], torch.full_like(at[:, :1], T)], 1).flip(1).cummin(1).values.flip(1)
        nxt_ch = torch.where(nxt_at < T, xc.gather(1, nxt_at.clamp(max=T - 1)), torch.full_like(xc, -1))
        use_cp = (heard[:, None, :] & (nxt_at[:, None, :] <= t_idx[None, :, None])
                  & ((c_after[:, :, None] - c_after[:, None, :]) < rm.NOTES))
        sharp_c = self.log_sharp_copy.exp().to(dtype)
        sc_c = sharp_c * torch.einsum("btd,bid->bti", q_cp - 0.5, keys - 0.5)
        sc_c = sc_c.masked_fill(~use_cp, float("-inf"))
        sc_c = torch.cat([torch.zeros_like(sc_c[:, :, :1]), sc_c], dim=2)
        w_c = torch.softmax(sc_c, dim=-1)[:, :, 1:]
        cp = torch.bmm(w_c, F.one_hot(nxt_ch.clamp(min=0), self.V).to(w_c.dtype))
        copy_g = (K_MAX * torch.sigmoid(self.copy_gain)).to(dtype)
        return self.beta.to(dtype) * (vout_after + copy_g * cp)

    def seq_loss(self, x, y, m, S, dt, ckpt=True, want_logits=False, dtype=torch.float32):
        xc, k_sil, yc, mc = l2.compress(x, y, m)
        if torch.is_grad_enabled():                                    # training: stretch half of the silences
            k_sil = stretch(k_sil, self.gap_rng)
        lg = self.seq_forward_cont(xc, k_sil, S, dt, dtype=dtype, use_ckpt=ckpt)
        ce = F.cross_entropy(lg.reshape(-1, self.V), yc.reshape(-1), reduction="none").view_as(mc)
        bits = (ce * mc).sum() / (mc.sum().clamp(min=1.0) * rm.LN2)
        return (bits, lg.detach()) if want_logits else bits

    # ---- one character at a time (remember.Stepper, timing.TimingStepper and every test call char)
    def start(self, B, ring=rm.NOTES, dtype=torch.float32):
        st = super().start(B, ring, dtype)
        st["pend"] = torch.zeros(B, dtype=torch.long, device=self.beta.device)
        return st

    def silence_state(self, st, pend, P):
        """The state after crossing each row's silence of pend characters in G substeps, with no input current."""
        dtype = P["dtype"]
        d = silence_steps(pend).to(dtype)                               # (B, G)
        g_in, C_in = P["in_rc"]
        g_ln, C_ln = P["lane_rc"]
        v_in, v_1, v_2, v_3, v_lane, v_4, v_out = (
            st["v_in"], st["v_1"], st["v_2"], st["v_3"], st["v_lane"], st["v_4"], st["v_out"])
        for j in range(G):
            dj = d[:, j:j + 1]
            v_in_n = torch.exp(-g_in * (dj / C_in)) * v_in
            m_in = 0.5 * (v_in + v_in_n)
            v_1_n = self.L1.step_one(self._gate_signal([m_in], [0], dtype), v_1, dj, P["L1"])
            m_1 = 0.5 * (v_1 + v_1_n)
            v_2_n = self.L2.step_one(self._gate_signal([m_in, m_1], [0, 1], dtype), v_2, dj, P["L2"])
            m_2 = 0.5 * (v_2 + v_2_n)
            v_3_n = self.L3.step_one(self._gate_signal([m_in, m_1, m_2], [0, 1, 2], dtype), v_3, dj, P["L3"])
            m_3 = 0.5 * (v_3 + v_3_n)
            v_ln_n = torch.exp(-g_ln * (dj / C_ln)) * v_lane
            m_ln = 0.5 * (v_lane + v_ln_n)
            v_4_n = self.L4.step_one(self._gate_signal([m_in, m_1, m_2, m_3, m_ln], [0, 1, 2, 3, 4], dtype),
                                     v_4, dj, P["L4"])
            m_4 = 0.5 * (v_4 + v_4_n)
            v_out_n = self.Lout.step_one(self._gate_signal([m_in, m_1, m_2, m_3, m_ln, m_4], [0, 1, 2, 3, 4, 5],
                                                           dtype), v_out, dj, P["Lout"])
            v_in, v_1, v_2, v_3, v_lane, v_4, v_out = v_in_n, v_1_n, v_2_n, v_3_n, v_ln_n, v_4_n, v_out_n
        return dict(st, v_in=v_in, v_1=v_1, v_2=v_2, v_3=v_3, v_lane=v_lane, v_4=v_4, v_out=v_out)

    def char(self, st, ch, S, dt, P, ckpt=False):
        sil = ch < 0
        if bool(sil.all()):                                             # nothing steps yet; the silence is counted
            out = dict(st)
            out["pend"] = st["pend"] + 1
            return out
        base = {k: v for k, v in st.items() if k != "pend"}
        quiet = self.silence_state(base, st["pend"], P)
        new = _Base.char(self, quiet, ch.clamp(min=0), S, dt, P)
        out = {k: torch.where(sil.view(-1, *([1] * (t.dim() - 1))), base[k], t) for k, t in new.items()}
        out["pend"] = torch.where(sil, st["pend"] + 1, torch.zeros_like(st["pend"]))
        return out


# ------------------------------------------------------------------------------------ runs
def build(arm, V, s, d, width=None, matmul_dtype=None):
    return LayeredContNet(V, s, d, width=width, matmul_dtype=matmul_dtype)


def load_cont(seed, dev):
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    saved = torch.load(ly.ckpt_path("L2", "turns12", seed, TAG), map_location=dev, weights_only=False)
    net = LayeredContNet(vocab.size, seed, dev, width=saved["W"])
    net.load_state_dict(saved["model"])
    net.eval()
    return net, vocab


def volts(st):
    return torch.cat([st[k] for k in ("v_1", "v_2", "v_3", "v_4")], -1)


@torch.no_grad()
def after_answer(net, vocab, dev, qs, gen):
    st = rm.Stepper(net, len(qs), dev)
    rm.feed_question(st, vocab, qs, dev, 0)
    rm.say(st, vocab, dev, gen)
    return st


@torch.no_grad()
def drift(net, vocab, dev, seed, long_chars=30 * MINUTE):
    """How far 1 s and 30 minutes of silence move layers 1-4's voltages after a question and its answer."""
    gen = torch.Generator(device=dev).manual_seed(7 + seed)
    st = after_answer(net, vocab, dev, ["What does a cat eat?"] * 4, gen)
    base = {k: v for k, v in st.st.items() if k != "pend"}
    p = st.st["pend"]
    h0 = volts(net.silence_state(base, p, st.P))
    h1 = volts(net.silence_state(base, p + SEC, st.P))
    h2 = volts(net.silence_state(base, p + long_chars, st.P))
    return dict(mean_abs_h=round(float(h0.abs().mean()), 4), change_after_1s=round(float((h1 - h0).abs().mean()), 4),
                change_after_30min=round(float((h2 - h0).abs().mean()), 4),
                change_from_1s_to_30min=round(float((h2 - h1).abs().mean()), 4))


def ridge_fit(X, y, alpha):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt.T @ ((s / (s * s + alpha)) * (U.T @ y))


@torch.no_grad()
def time_probe(net, vocab, dev, seed, n=1200, batch=200):
    """Can a linear readout tell, from layers 1-4's voltages alone, how long a silence after an answer lasted?"""
    rng = np.random.default_rng(1500 + seed)
    gen = torch.Generator(device=dev).manual_seed(1600 + seed)
    qs_all = [q["q"] for q in an.all_questions()]
    feats, gaps = [], []
    for b0 in range(0, n, batch):
        qs = [qs_all[int(i)] for i in rng.integers(0, len(qs_all), batch)]
        st = after_answer(net, vocab, dev, qs, gen)
        g = np.round(np.exp(rng.uniform(math.log(LONG_LO), math.log(LONG_HI), batch))).astype(np.int64)
        base = {k: v for k, v in st.st.items() if k != "pend"}
        pend = st.st["pend"] + torch.from_numpy(g).to(dev)
        feats.append(volts(net.silence_state(base, pend, st.P)).double().cpu().numpy())
        gaps.append(pend.cpu().numpy() * talk.CHAR_S)
    X, sec = np.concatenate(feats), np.concatenate(gaps)
    y = np.log2(sec)
    tr, te = slice(0, n // 2), slice(n // 2, n)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = (X - mu) / sd
    ym = y[tr].mean()
    alphas = [10.0 ** e for e in range(-3, 5)]
    folds = np.array_split(np.arange(n // 2), 5)
    cv = []
    for a in alphas:
        err = []
        for f in folds:
            keep = np.setdiff1d(np.arange(n // 2), f)
            w = ridge_fit(Z[tr][keep], y[tr][keep] - y[tr][keep].mean(), a)
            err.append(np.median(np.abs(Z[tr][f] @ w + y[tr][keep].mean() - y[tr][f])))
        cv.append(float(np.mean(err)))
    a_best = alphas[int(np.argmin(cv))]
    w = ridge_fit(Z[tr], y[tr] - ym, a_best)
    pred = Z[te] @ w + ym
    err = np.abs(pred - y[te])
    r2 = 1.0 - float(np.sum((pred - y[te]) ** 2) / np.sum((y[te] - y[te].mean()) ** 2))
    by = {}
    for lo, hi, name in ((1, 10, "1-10 s"), (10, 100, "10-100 s"), (100, 1000, "100-1000 s"), (1000, 1e9, "1000-1800 s")):
        sel = (sec[te] >= lo) & (sec[te] < hi)
        by[name] = round(float(np.median(err[sel])), 3) if sel.any() else None
    guess = float(np.median(np.abs(ym - y[te])))
    return dict(n_train=n // 2, n_test=n - n // 2, alpha=a_best, cv_median_err=[round(c, 4) for c in cv],
                median_err_log2=round(float(np.median(err)), 4), mean_err_log2=round(float(err.mean()), 4),
                r2=round(r2, 4), median_err_by_gap=by, guessing_the_mean_median_err=round(guess, 4))


def day_of_talk(net, vocab, dev, seed):
    """y6_talk.run_one (Y6t's day of talk) for this network; a silence of n characters is added to its count."""
    import y1_hdt as y1
    import y6_talk as y6

    def setup():
        rm.set_data("turns12")
        rm.load = lambda arm, s, d: (net, vocab, dict(config=dict(arm="L2c", source=f"seed {seed}"),
                                                      state=dict(history=[])))

    y1.setup = setup
    y6.OUT = OUT
    _silence = y6.DayStepper.silence

    def silence(self, n):
        if n > 0 and isinstance(self.net, LayeredContNet):
            self.st = dict(self.st, pend=self.st["pend"] + int(n))
            return
        _silence(self, n)

    y6.DayStepper.silence = silence
    y6.drift = drift
    y6.run_one("L2c", seed, dev)


def after_training(net, vocab, dev, seed):
    import y1_hdt as y1
    t0 = time.perf_counter()
    name = f"L2c_s{seed}"
    res = tm.eval_model_timing(name, net, vocab, dev, seed=seed, S_rate=4, skip=False, pauses=PAUSES, do_slow=True)
    rm.set_data("turns12")
    s60 = y1.session60(net, vocab, dev, seed)
    print(f"[60-turn {name}] naming by round: {[r['names_subject_pct'] for r in s60]}", flush=True)
    res["session60_plain256"] = s60
    res["time_probe"] = time_probe(net, vocab, dev, seed)
    print(f"[{name}] time probe: {json.dumps(res['time_probe'])}", flush=True)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"timing_{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"saved timing_{name}.json ({res['seconds']} s)", flush=True)
    day_of_talk(net, vocab, dev, seed)


def cmd_train(seed, dev):
    ly.OUT = OUT
    ly.LayeredCircuitNet = build
    try:
        ly.train_and_eval("L2", seed, dev, chunk_t=32, chunk_t12=8, tag=TAG)
    finally:
        ly.LayeredCircuitNet = _Base
    net, vocab = load_cont(seed, dev)
    after_training(net, vocab, dev, seed)


# ------------------------------------------------------------------------------------ digest
def digest():
    L = ["L2c: THE LAYERED TWO-GATE CIRCUIT IN CONTINUOUS TIME (l2_cont.py; pass_marks_l2c_continuous.txt)", "",
         "Conversation marks after the 12-turn stage (layered.eval_stage, as for L2 and L2-dt):",
         "seed | M1     M2/ctrl      C1     new subj  T1/ctrl      S2 in/fresh (ratio)  loops  S1 words/fin | held-out | "
         "marks missed"]
    lc = {k: {} for k in PRED}
    for seed in (1, 2, 3):
        p = OUT / f"layered_{TAG}L2_s{seed}.json"
        st = json.loads(p.read_text(encoding="utf-8"))["stages"] if p.exists() else {}
        if "turns12" not in st:
            L.append(f"{seed}    | not finished")
            continue
        ev = st["turns12"]["eval"]
        hb = st["turns12"]["history"][-1]["held_out_bits"] if st["turns12"]["history"] else float("nan")
        ok = l2.conversation_marks(ev)
        lc["LC1"][seed] = all(ok.values())
        L.append(f"{seed}    | {ev['M1']:5.1f}  {ev['M2']:5.1f}/{ev['M2_ctrl']:4.2f}  {ev['C1']:5.1f}  "
                 f"{ev['new_subj']:5.1f}     {ev['T1']:5.1f}/{ev['T1_ctrl']:4.2f}   {ev['S2_in']:5.1f}/{ev['S2_fresh']:5.1f} "
                 f"({ev['S2_ratio']:5.1f}%)  {ev['loops']:5.2f}  {ev['S1_words']:5.1f}/{ev['S1_fin']:5.1f} | "
                 f"{hb:.4f}   | {[k for k, v in ok.items() if not v] or 'none'}")
    L += ["", "timing.py's card: naming the subject of a new pairing / of a follow-up after each pause (%), slow typing,",
          "and Y1's 60-turn session (naming by round of 12 turns).",
          "net    seed |   0 s        1 s        5 s        20 s       60 s     | slow  | 60-turn rounds"]
    probes = {}
    for seed in (1, 2, 3):
        q = OUT / f"timing_L2c_s{seed}.json"
        if not q.exists():
            L.append(f"L2c    {seed}    | not finished")
            continue
        raw = json.loads(q.read_text(encoding="utf-8"))
        r = l2.timing_row(raw)
        lc["LC2"][seed] = r[60][0] >= r[0][0] - 5.0 and r[60][1] >= r[0][1] - 5.0
        probes[seed] = raw.get("time_probe")
        L.append(f"L2c    {seed}    | " + "  ".join(f"{r[ps][0]:4.1f}/{r[ps][1]:4.1f}" for ps in PAUSES)
                 + f" | {r['slow']:5.1f} | {' '.join(f'{v:5.1f}' for v in r['rounds'])}")
    L.append("Reference, L2-dt (12 December): 60 s naming 72.5-74.7% with no loss from 0 s; L2 stepped through every "
             "silence: 12.1-51.7% after 60 s.")
    L += ["", "Y6t, a day of talk: follow-up named/control after 1 s, 1 min, 5 min, 30 min | day session named loops "
          "| after Hello + 30 min / from rest | drift after 1 s, 30 min (mean |V| change)"]
    for seed in (1, 2, 3):
        q = OUT / f"L2c_s{seed}.json"
        if not q.exists():
            L.append(f"L2c    {seed}    | not finished")
            continue
        r = json.loads(q.read_text(encoding="utf-8"))
        fb, sd, fc, dr = r["followup"], r["session_day"], r["fresh_after_30min"], r.get("drift") or {}
        b1, b30 = fb["1 s"], fb["1800 s"]
        lc["LC3"][seed] = (b30["names_subject_pct"] >= b1["names_subject_pct"] - 10.0
                           and b30["names_subject_pct"] >= 3 * b30["control_pct"])
        L.append(f"L2c    {seed}    | " + "  ".join(f"{fb[k]['names_subject_pct']:5.1f}/{fb[k]['control_pct']:4.1f}"
                                                   for k in ("1 s", "60 s", "300 s", "1800 s"))
                 + f" | {sd['names_subject_in_session_pct']:5.1f} {sd['loops_pct']:5.1f} | "
                 f"{fc['after_hello_and_quiet_pct']:5.1f} / {fc['from_rest_pct']:5.1f} | "
                 f"{dr.get('change_after_1s')} {dr.get('change_after_30min')}")
    L.append("Reference, L2-dt (13 December): follow-ups 56.8/58.5/54.3-59.0% from 1 s to 30 min, flat (Y6t b passes).")
    L += ["", "The elapsed-time probe: log2 of a silence of 1 s to 30 min read from layers 1-4's voltages (ridge, 600 "
          "rows to fit, 600 to judge). Median error in log2 (0.585 = a factor of 1.5)."]
    for seed in (1, 2, 3):
        p = probes.get(seed)
        if not p:
            L.append(f"L2c    {seed}    | not finished")
            continue
        lc["LC4"][seed] = p["median_err_log2"] <= 0.585
        L.append(f"L2c    {seed}    | median {p['median_err_log2']:.3f}  mean {p['mean_err_log2']:.3f}  R2 {p['r2']:.3f}  "
                 f"by gap {p['median_err_by_gap']}  (guessing the mean: {p['guessing_the_mean_median_err']:.3f}; "
                 f"ridge strength {p['alpha']:g})")
    L.append("")
    for k, desc in (("LC1", "conversation marks"), ("LC2", "60 s pause within 5 points"),
                    ("LC3", "30 min follow-ups within 10 points of 1 s, 3x control"),
                    ("LC4", "probe median error <= factor 1.5")):
        got = [lc[k].get(s) for s in (1, 2, 3)]
        res = "PASS" if all(g is True for g in got) else ("FAIL" if any(g is False for g in got) else "not judged")
        L.append(f"{k} ({desc}): {res} {got} (prediction {PRED[k]}%)")
    done = all(len(lc[k]) == 3 for k in PRED)
    if done:
        a = all(all(lc[k].values()) for k in ("LC1", "LC2", "LC3"))
        b = all(lc["LC4"].values())
        L.append("What it changes (fixed before the run): " + (
            ("v1's core runs continuously, with no elapsed-time input, and the separate clock goes." if b else
             "v1's core runs continuously, with no elapsed-time input; the clock stays.") if a else
            "v1 keeps L2-dt and the clock (the plan as it stands)."))
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text, end="")


# ------------------------------------------------------------------------------------ selftest
def check(dev):
    fails = []

    def ck(ok, msg):
        print(f"selftest {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(msg)

    rm.set_data("turns")
    vocab = rm.vocab_of_text()
    V = vocab.size
    NL, _ = rm.vocab_ids(vocab)
    text = split_text(load_text(rm.TEXT))[0]
    runs3 = tn.Turns(text, vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=3, max_heard=256)
    runs12 = tn.Turns(text, vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=12, max_heard=1536)

    # 1. the substeps
    k = torch.tensor([0, 1, 3, 4, 5, 50, 3000, LONG_HI], dtype=torch.long)
    d = silence_steps(k)
    sums = d.sum(-1)
    gap = k.double() * talk.CHAR_S
    rel = float(((sums - gap).abs() / gap.clamp_min(1e-12)).max())
    first_ok = bool(torch.allclose(d[4:, 0], torch.full((4,), FIRST, dtype=torch.float64), rtol=1e-6))
    grow = bool((d[4:, 1:] > d[4:, :-1]).all())
    ck(rel < 1e-9 and first_ok and grow and float(d[0].abs().sum()) == 0.0 and bool((d[1, :] == d[1, 0]).all()),
       f"silence_steps: sums equal each gap (worst {rel:.1e}), first substep 20 ms above {G} characters, growing; "
       f"30 min = {', '.join(f'{v:.3g}' for v in d[-1].tolist())} s")

    # 2. one character at a time = training's all-at-once logits, with gaps up to 30 minutes, past 256 notes
    net = LayeredContNet(V, 5, dev, width=100)
    x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs12.batch(1, 0, 3), None, NL, False))
    xc, ksil, yc, mc = l2.compress(x, y, m)
    k2 = ksil.clone()
    cyc = torch.tensor([3000, LONG_HI, 7, 250, 0], device=dev)
    nz = torch.nonzero(k2 > 0)
    for i, (b, t) in enumerate(nz.tolist()):
        if i % 2 == 0:
            k2[b, t] = cyc[(i // 2) % len(cyc)] if cyc[(i // 2) % len(cyc)] > 0 else k2[b, t]
    long_enough = int((xc >= 0).sum(1).max()) > rm.NOTES + 20 and int(k2.max()) == LONG_HI
    for S, dtype, tol in ((4, torch.float64, 1e-9), (2, torch.float64, 1e-9), (4, torch.float32, 2e-3)):
        dt = talk.CHAR_S / S
        with torch.no_grad():
            lg = net.seq_forward_cont(xc, k2, S, dt, dtype=dtype)
            P = net.physical(dtype)
            st = net.start(xc.shape[0], dtype=dtype)
            worst = 0.0
            for t in range(xc.shape[1]):
                st = dict(st, pend=k2[:, t])
                st = net.char(st, xc[:, t], S, dt, P)
                worst = max(worst, float((net.logits(st) - lg[:, t]).abs().max()))
        ck(worst < tol and long_enough,
           f"S={S} {str(dtype)[6:]}: stepping matches the all-at-once logits on 3 twelve-turn runs with gaps up to "
           f"30 min ({int((xc >= 0).sum())} characters, longest {int((xc >= 0).sum(1).max())} > 256 notes; "
           f"largest gap {worst:.1e})")

    # 3. silent characters fed one by one = the same gap crossed at once; a silence of 0 changes nothing
    P = net.physical(torch.float64)
    a_ch = torch.full((2,), int(vocab.encode("A")[0]), dtype=torch.long, device=dev)
    sa = rm.Stepper(net, 2, dev)
    sa.P = P
    sa.st = net.start(2, dtype=torch.float64)
    rm.feed_question(sa, vocab, ["what is a cat?"] * 2, dev, 0)
    before = {k_: v.clone() for k_, v in sa.st.items()}
    sa.silence(3000)
    held = all(torch.equal(before[k_], sa.st[k_]) for k_ in before if k_ != "pend") and int(sa.st["pend"][0]) == 3000
    sa.feed(a_ch)
    st_b = dict(before, pend=before["pend"] + 3000)
    st_b = net.char(st_b, a_ch, talk.LM_STEPS, talk.CHAR_S / talk.LM_STEPS, P)
    same = max(float((sa.st[k_].double() - st_b[k_].double()).abs().max()) for k_ in ("v_1", "v_2", "v_3", "v_4"))
    base = {k_: v for k_, v in before.items() if k_ != "pend"}
    zero = net.silence_state(base, torch.zeros(2, dtype=torch.long, device=dev), P)
    nothing = all(torch.equal(zero[k_], base[k_]) for k_ in base)
    ck(held and same < 1e-12 and nothing, f"3000 silent characters are counted, then crossed as one 60 s gap "
       f"(largest difference {same:.1e}); a silence of 0 changes nothing")

    # 4. the 4-substep crossing against 20 ms stepping (12,000 substeps of 5 ms for 60 s), on a trained-looking state
    full = LayeredContNet(V, 1, dev)
    Pf = full.physical(torch.float64)
    sf = rm.Stepper(full, 4, dev)
    sf.P = Pf
    sf.st = full.start(4, dtype=torch.float64)
    rm.feed_question(sf, vocab, ["what does a dog eat?"] * 4, dev, 0)
    b0 = {k_: v for k_, v in sf.st.items() if k_ != "pend"}
    gaps = {}
    for secs in (1, 60):
        coarse = full.silence_state(b0, torch.full((4,), secs * SEC, dtype=torch.long, device=dev), Pf)
        fine = b0
        one = torch.ones(4, dtype=torch.long, device=dev)
        for _ in range(secs * SEC):
            fine = full.silence_state(fine, one, Pf)
        gaps[secs] = float((volts(coarse) - volts(fine)).abs().mean())
    ck(max(gaps.values()) < 0.1, f"4 substeps against 20 ms stepping: mean |V| gap {gaps[1]:.4f} after 1 s, "
       f"{gaps[60]:.4f} after 60 s")

    # 5. a slow quarter, no new parameters, finite losses and gradients into the slow nodes at S = 2 and 4
    l2net = _Base("L2", V, 1, dev)
    n_c, n_l2 = full.active_trainable_count(), l2net.active_trainable_count()
    caps = []
    ok_cap = True
    for layer in (full.L1, full.L2, full.L3, full.L4):
        C = layer.physical(torch.float64)[3]
        s = layer.slow
        ok_cap = ok_cap and bool((C[s] > 2.0).all()) and bool((C[~s] <= 2.0).all())
        caps.append(f"{int(s.sum())}/{layer.width} slow, {float(C[s].min()):.2f}-{float(C[s].max()):.0f}")
    out_same = full.Lout.cap_hi == 2.0
    ck(n_c == n_l2 and ok_cap and out_same, f"active trainable {n_c:,} (L2's {n_l2:,}); layers 1-4: {'; '.join(caps)}; "
       "output layer as L2's")
    x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs3.batch(1, 0, 16), None, NL, False))
    for S in (2, 4):
        full.zero_grad(set_to_none=True)
        loss = full.seq_loss(x, y, m, S, talk.CHAR_S / S, ckpt=True)
        loss.backward()
        gc = full.L3.c.grad
        gslow = float(gc[full.L3.slow].abs().mean()) if gc is not None else 0.0
        ck(bool(torch.isfinite(loss)) and gc is not None and bool(torch.isfinite(gc).all()) and gslow > 0,
           f"S={S}: loss {float(loss.detach()):.3f} bits, mean |gradient| into layer 3's slow capacitances {gslow:.2e}")

    # 6. layered.train_and_eval builds L2c when told to, and its results go to results/l2_cont
    ly.OUT = OUT
    ly.LayeredCircuitNet = build
    built = ly.LayeredCircuitNet("L2", V, 1, dev, matmul_dtype=None)
    ly.LayeredCircuitNet = _Base
    ck(isinstance(built, LayeredContNet) and ly.ckpt_path("L2", "turns12", 1, TAG).name == "layered_turns12_cont_L2_s1.pt"
       and OUT.name == "l2_cont", "train_and_eval builds L2c; networks layered_<stage>_cont_L2_s<seed>.pt; results/l2_cont")

    print(f"selftest {'PASS' if not fails else 'FAIL'}", flush=True)
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "after", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    if a.cmd == "train":
        cmd_train(a.seed, dev)
    elif a.cmd == "after":
        net, vocab = load_cont(a.seed, dev)
        after_training(net, vocab, dev, a.seed)
    else:
        digest()
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
