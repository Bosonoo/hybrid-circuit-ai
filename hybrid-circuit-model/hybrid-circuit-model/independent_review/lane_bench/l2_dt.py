#!/usr/bin/env python3
"""L2-dt: the layered two-gate circuit (layered.py's L2) with H-dt's treatment of time.

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_l2dt.txt.

  python -I -B -u l2_dt.py check                  # selftest; nothing trains unless it passes
  python -I -B -u l2_dt.py train --seed 1         # layered.py's L2 recipe and tests, then timing.py's card
  python -I -B -u l2_dt.py timing_l2 --seed 2     # the comparison: timing.py's card for the plain L2 network
  python -I -B -u l2_dt.py digest

What changes from L2 (layered.LayeredCircuitNet, arm "L2"), and nothing else:
 1. A silent character takes no step. Every voltage, note and pointer is held as it is until the next heard
    character. In training the silences are taken out of each run exactly as timing.HDeltaT.compress_batch does
    (checked against it in the selftest).
 2. One more input node, the elapsed-time input. During the S substeps of a heard character it is driven with the
    current k_dt * log(k + 1) / log(51), where k is the number of silent characters before that character:
    H-dt's elapsed-time feature, divided by log(51) so that the practised range (1 to 50 silent characters, 20 ms
    to 1 s) spans 0 to 1 as a character input does. It joins the character inputs in every layer (rising gates
    only, identity-initialised gate, the same RC node). k_dt = K_MAX * sigmoid(dt_gain), learned from 0.
Everything else is layered.py's, unchanged: the layers, width 262, two gates a node, log capacitances up to 2 s,
the 256-note notebook and copy path, and the recipe (S drawn from 2 and 4, 1,750 updates of 1-3-turn runs at
lr 0.02, then 350 of 12-turn runs at lr 0.005, batches of 128, chunks of 32 and 8 as for L2 seeds 2 and 3 on
Modal) and the tests after each stage (layered.eval_stage).
Networks: layered_<stage>_dt_L2_s<seed>.pt beside L2's; results: results/l2_dt/.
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
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import answer as an  # noqa: E402  (puts the project on the path)
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
import timing as tm  # noqa: E402
import layered as ly  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402
from model.circuit import K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "l2_dt"
TAG = "dt_"
DT_SCALE = 1.0 / math.log(rm.SIL_MAX + 1.0)
_Base = ly.LayeredCircuitNet          # the original class, kept before train() points layered.py at L2-dt
PAUSES = (0, 1, 5, 20, 60)
# The comparison for seed 1: this PC's results/timing/timing_layered_L2_s1.json (Gemini, 12 Dec, normal stepping,
# S = 4, the same timing.eval_model_timing card). pause: (new-pairing naming %, follow-up naming %).
L2_S1_TIMING = {0: (85.28, 66.24), 1: (85.28, 61.97), 5: (88.3, 61.11), 20: (84.15, 52.14), 60: (30.57, 20.51),
                "slow": 61.13}


def compress(x, y, m):
    """timing.HDeltaT.compress_batch, vectorised: the silences taken out of (x, y, m); each heard character carries
    the number of silent characters before it (the network takes log(k + 1) in its own precision, as char() does).
    Returns (xc, k_sil, yc, mc) on x's device."""
    dev = x.device
    xn, yn, mn = x.cpu().numpy(), y.cpu().numpy(), m.cpu().numpy()
    B = xn.shape[0]
    heard = xn >= 0
    lens = heard.sum(1)
    Tc = max(1, int(lens.max()))
    xc = np.zeros((B, Tc), dtype=np.int64)
    kk = np.zeros((B, Tc), dtype=np.int64)
    yc = np.zeros((B, Tc), dtype=np.int64)
    mc = np.zeros((B, Tc), dtype=np.float32)
    quiet = np.cumsum(~heard, axis=1)
    for b in range(B):
        idx = np.nonzero(heard[b])[0]
        n = len(idx)
        if n == 0:
            continue
        k = np.diff(np.concatenate([[0], quiet[b, idx]]))
        xc[b, :n] = xn[b, idx]
        kk[b, :n] = k
        yc[b, :n] = yn[b, idx]
        mc[b, :n] = mn[b, idx]
    return (torch.from_numpy(xc).to(dev), torch.from_numpy(kk).to(dev),
            torch.from_numpy(yc).to(dev), torch.from_numpy(mc).to(dev))


class LayeredDtNet(_Base):
    """layered.py's L2 with an elapsed-time input node and no step for a silent character."""

    def __init__(self, V, seed, dev, width=None, matmul_dtype=None):
        nn.Module.__init__(self)
        self.arm, self.V, self.V_in = "L2dt", V, V + 1
        self.gpn = 2
        self.W = width or 262
        self.matmul_dtype = matmul_dtype
        self.n_note = rm.N_NOTE
        torch.manual_seed(seed)
        Vi, W, nn_ = V + 1, self.W, rm.N_NOTE
        f64 = dict(dtype=torch.float64, device=dev)
        # Input & recall lane physics (as layered.py; the input block has the extra elapsed-time node at index V)
        self.in_gain = nn.Parameter(torch.zeros((), **f64))
        self.dt_gain = nn.Parameter(torch.zeros((), **f64))
        self.lane_gain = nn.Parameter(torch.zeros((), **f64))
        self.c_in = nn.Parameter(torch.full((Vi,), -8.0, **f64))
        self.w_leak_in = nn.Parameter(torch.full((Vi,), _logit(0.9), **f64))
        self.c_lane = nn.Parameter(torch.full((nn_,), -8.0, **f64))
        self.w_leak_lane = nn.Parameter(torch.full((nn_,), _logit(0.9), **f64))
        # Per-block gate parameters (inputs, L1, L2, L3, recall lanes, L4)
        self.gate_a = nn.ParameterList()
        self.gate_b = nn.ParameterList()
        for idx, (sz, is_id) in enumerate(zip([Vi, W, W, W, nn_, W], [True, False, False, False, True, False])):
            a, b = ly._init_node_gates(sz, self.gpn, seed * 31 + 100 + idx, dev, identity=is_id)
            self.gate_a.append(nn.Parameter(a))
            self.gate_b.append(nn.Parameter(b))
        kw = dict(rise_only_first=Vi, log_cap=True, cap_hi=2.0)
        self.L1 = ly.ConductanceLayer(Vi, W, self.gpn, seed + 1, dev, **kw)
        self.L2 = ly.ConductanceLayer(Vi + W, W, self.gpn, seed + 2, dev, **kw)
        self.L3 = ly.ConductanceLayer(Vi + 2 * W, W, self.gpn, seed + 3, dev, **kw)
        lane_lo = Vi + 3 * W
        lanes = ((lane_lo, lane_lo + nn_),)
        self.L4 = ly.ConductanceLayer(Vi + 3 * W + nn_, W, self.gpn, seed + 4, dev, lane_slices=lanes, **kw)
        self.Lout = ly.ConductanceLayer(Vi + 4 * W + nn_, V, self.gpn, seed + 5, dev, lane_slices=lanes, **kw)
        # Notebook & copy parameters (as layered.py)
        self.log_sharp = nn.Parameter(torch.tensor(math.log(4.0), **f64))
        self.log_sharp_copy = nn.Parameter(torch.tensor(math.log(4.0), **f64))
        self.copy_gain = nn.Parameter(torch.tensor(-1.0, **f64))
        self.beta = nn.Parameter(torch.tensor(8.0, **f64))

    def _rest_blocks(self, B, dtype, dev):
        blocks = list(super()._rest_blocks(B, dtype, dev))
        blocks[0] = torch.zeros(B, self.V_in, dtype=dtype, device=dev)
        return tuple(blocks)

    def _in_current(self, ch, dt_log, dtype):
        """Input currents (..., V + 1): the character's one-hot times k_in, then the elapsed-time node."""
        k_in = (K_MAX * torch.sigmoid(self.in_gain)).to(dtype)
        k_dt = (K_MAX * torch.sigmoid(self.dt_gain)).to(dtype)
        return torch.cat([F.one_hot(ch, self.V).to(dtype) * k_in,
                          (dt_log.to(dtype) * (DT_SCALE * k_dt))[..., None]], -1)

    # ---- training: layered.seq_forward on the compressed run; only the input currents differ
    def seq_forward_dt(self, xc, k_sil, S, dt, dtype=torch.float32, use_ckpt=False):
        B, T = xc.shape
        dt_log = torch.log(k_sil.to(dtype) + 1.0)                     # as char() computes it from its count
        dev = xc.device
        N = T * S
        v0_in, v0_1, v0_2, v0_3, v0_lane, v0_4, v0_out = self._rest_blocks(B, dtype, dev)

        sil = xc < 0                                                    # none left after compress()
        I_char = self._in_current(xc.clamp(min=0), dt_log, dtype) * (~sil).to(dtype)[..., None]
        I_in = I_char[:, :, None, :].expand(B, T, S, self.V_in).reshape(B, N, self.V_in)
        g_in, C_in = self._cap_rc(self.c_in, self.w_leak_in, dtype)
        v_in = self._rc_scan(I_in, v0_in, g_in, C_in, dt)
        m_in = 0.5 * (v_in[:, :-1] + v_in[:, 1:])

        def run_layer(layer, vm_list, bids, v0):
            s_mid = self._gate_signal(vm_list, bids, dtype)
            return layer.forward_scan(s_mid, v0, dt, dtype=dtype, matmul_dtype=self.matmul_dtype)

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

        v3_before = v_3[:, 0:N:S, :]
        v3_after = v_3[:, S:N + 1:S, :]
        nn_ = rm.N_NOTE
        keys = rm.q8(v3_after[:, :, :nn_])
        vals = rm.q8(v3_after[:, :, nn_:2 * nn_])
        q_rec = v3_before[:, :, 2 * nn_:3 * nn_]

        heard = ~sil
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
        I_lane = (rec * lane_k)[:, :, None, :].expand(B, T, S, nn_).reshape(B, N, nn_)
        g_ln, C_ln = self._cap_rc(self.c_lane, self.w_leak_lane, dtype)
        v_lane = self._rc_scan(I_lane, v0_lane, g_ln, C_ln, dt)
        m_lane = 0.5 * (v_lane[:, :-1] + v_lane[:, 1:])

        v_4 = (checkpoint(lambda a, b, c, d, e: run_layer(self.L4, [a, b, c, d, e], [0, 1, 2, 3, 4], v0_4),
                          m_in, m_1, m_2, m_3, m_lane, use_reentrant=False)
               if use_ckpt else run_layer(self.L4, [m_in, m_1, m_2, m_3, m_lane], [0, 1, 2, 3, 4], v0_4))
        m_4 = 0.5 * (v_4[:, :-1] + v_4[:, 1:])
        v_out = (checkpoint(lambda a, b, c, d, e, f: run_layer(self.Lout, [a, b, c, d, e, f], [0, 1, 2, 3, 4, 5],
                                                                v0_out),
                            m_in, m_1, m_2, m_3, m_lane, m_4, use_reentrant=False)
                 if use_ckpt else run_layer(self.Lout, [m_in, m_1, m_2, m_3, m_lane, m_4], [0, 1, 2, 3, 4, 5], v0_out))
        vout_after = v_out[:, S:N + 1:S, :]

        v4_after = v_4[:, S:N + 1:S, :]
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
        xc, k_sil, yc, mc = compress(x, y, m)
        lg = self.seq_forward_dt(xc, k_sil, S, dt, dtype=dtype, use_ckpt=ckpt)
        ce = F.cross_entropy(lg.reshape(-1, self.V), yc.reshape(-1), reduction="none").view_as(mc)
        bits = (ce * mc).sum() / (mc.sum().clamp(min=1.0) * rm.LN2)
        return (bits, lg.detach()) if want_logits else bits

    # ---- one character at a time (remember.Stepper, timing.TimingStepper and every test call char)
    def start(self, B, ring=rm.NOTES, dtype=torch.float32):
        st = super().start(B, ring, dtype)
        st["pend"] = torch.zeros(B, dtype=torch.long, device=self.beta.device)
        return st

    def char(self, st, ch, S, dt, P, ckpt=False):
        sil = ch < 0
        if bool(sil.all()):                                             # nothing steps; the pause is counted
            out = dict(st)
            out["pend"] = st["pend"] + 1
            return out
        base = {k: v for k, v in st.items() if k != "pend"}
        dt_log = torch.log(st["pend"].to(P["dtype"]) + 1.0)
        new = self._char_heard(base, ch.clamp(min=0), dt_log, S, dt, P)
        out = {k: torch.where(sil.view(-1, *([1] * (t.dim() - 1))), base[k], t) for k, t in new.items()}
        out["pend"] = torch.where(sil, st["pend"] + 1, torch.zeros_like(st["pend"]))
        return out

    def _char_heard(self, st, ch, dt_log, S, dt, P):
        """layered.LayeredCircuitNet.char for a heard character, with the elapsed-time input."""
        dtype = P["dtype"]
        B = ch.shape[0]
        nn_ = rm.N_NOTE
        q_rec = st["v_3"][:, 2 * nn_:3 * nn_]
        rec = rm.attend(q_rec, st["keys"], st["vals"], st["valid"], self.log_sharp.exp().to(dtype))
        lane_k = (K_MAX * torch.sigmoid(self.lane_gain)).to(dtype)
        I_lane = rec * lane_k
        I_in = self._in_current(ch, dt_log, dtype)

        ring = st["keys"].shape[1]
        last = ((st["pos"] - 1) % ring)[:, None]
        fill = (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
        nxt = torch.where(fill[:, None], st["nxt"].scatter(1, last, ch[:, None]), st["nxt"])

        g_in, C_in = P["in_rc"]
        g_ln, C_ln = P["lane_rc"]
        a_in = torch.exp(-g_in * (dt / C_in))
        b_in = (-torch.expm1(-g_in * (dt / C_in))) * (I_in / g_in.clamp_min(ly._TINY))
        a_ln = torch.exp(-g_ln * (dt / C_ln))
        b_ln = (-torch.expm1(-g_ln * (dt / C_ln))) * (I_lane / g_ln.clamp_min(ly._TINY))

        v_in, v_1, v_2, v_3, v_lane, v_4, v_out = (
            st["v_in"], st["v_1"], st["v_2"], st["v_3"], st["v_lane"], st["v_4"], st["v_out"])
        for _ in range(S):
            v_in_n = a_in * v_in + b_in
            m_in = 0.5 * (v_in + v_in_n)
            v_1_n = self.L1.step_one(self._gate_signal([m_in], [0], dtype), v_1, dt, P["L1"])
            m_1 = 0.5 * (v_1 + v_1_n)
            v_2_n = self.L2.step_one(self._gate_signal([m_in, m_1], [0, 1], dtype), v_2, dt, P["L2"])
            m_2 = 0.5 * (v_2 + v_2_n)
            v_3_n = self.L3.step_one(self._gate_signal([m_in, m_1, m_2], [0, 1, 2], dtype), v_3, dt, P["L3"])
            m_3 = 0.5 * (v_3 + v_3_n)
            v_ln_n = a_ln * v_lane + b_ln
            m_ln = 0.5 * (v_lane + v_ln_n)
            v_4_n = self.L4.step_one(self._gate_signal([m_in, m_1, m_2, m_3, m_ln], [0, 1, 2, 3, 4], dtype),
                                     v_4, dt, P["L4"])
            m_4 = 0.5 * (v_4 + v_4_n)
            v_out_n = self.Lout.step_one(self._gate_signal([m_in, m_1, m_2, m_3, m_ln, m_4], [0, 1, 2, 3, 4, 5],
                                                           dtype), v_out, dt, P["Lout"])
            v_in, v_1, v_2, v_3, v_lane, v_4, v_out = v_in_n, v_1_n, v_2_n, v_3_n, v_ln_n, v_4_n, v_out_n

        idx = (st["pos"] % ring)[:, None, None].expand(B, 1, nn_)
        keys = st["keys"].scatter(1, idx, rm.q8(v_3[:, :nn_])[:, None])
        vals = st["vals"].scatter(1, idx, rm.q8(v_3[:, nn_:2 * nn_])[:, None])
        valid = st["valid"].scatter(1, idx[:, :, 0], torch.ones_like(idx[:, :, 0], dtype=torch.bool))
        nxt = nxt.scatter(1, idx[:, :, 0], torch.full_like(idx[:, :, 0], -1))
        copy = rm.copy_read(v_4[:, :nn_], keys, valid, nxt, self.log_sharp_copy.exp().to(dtype), self.V)
        return dict(v_in=v_in, v_1=v_1, v_2=v_2, v_3=v_3, v_lane=v_lane, v_4=v_4, v_out=v_out,
                    keys=keys, vals=vals, valid=valid, nxt=nxt, pos=st["pos"] + 1, copy=copy)


class LayeredTimingStepper(tm.TimingStepper):
    """probes_10_11_dec/layered_timing_eval.py's stepper (Gemini, 12 Dec), copied unchanged: L2 is a circuit."""

    def __init__(self, net, B, dev, temp=an.ANSWER_TEMP, S_rate=4, skip=False):
        self.net, self.B, self.dev, self.temp = net, B, dev, temp
        self.S_rate, self.skip = S_rate, skip
        self.is_circuit = True
        self.is_hdt = False
        self.steps_taken = 0
        with torch.no_grad():
            self.P = net.physical()
            self.st = net.start(B)
        self.pending_sil = torch.zeros(B, dtype=torch.long, device=dev)


# ------------------------------------------------------------------------------------ runs
def load_dt(seed, dev):
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    path = ly.ckpt_path("L2", "turns12", seed, TAG)
    saved = torch.load(path, map_location=dev, weights_only=False)
    net = LayeredDtNet(vocab.size, seed, dev, width=saved["W"])
    net.load_state_dict(saved["model"])
    net.eval()
    return net, vocab


def after_training(net, vocab, dev, seed, name, out_name):
    """timing.py's card (pauses 0-60 s, follow-ups, slow typing) and Y1's 60-turn session, written to OUT."""
    import y1_hdt as y1
    t0 = time.perf_counter()
    res = tm.eval_model_timing(name, net, vocab, dev, seed=seed, S_rate=4, skip=False, pauses=PAUSES, do_slow=True)
    rm.set_data("turns12")
    s60 = y1.session60(net, vocab, dev, seed)
    print(f"[60-turn {name}] naming by round: {[r['names_subject_pct'] for r in s60]}", flush=True)
    res["session60_plain256"] = s60
    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / out_name).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"saved {out_name} ({res['seconds']} s)", flush=True)


def cmd_train(seed, dev):
    ly.OUT = OUT
    ly.LayeredCircuitNet = lambda arm, V, s, d, width=None, matmul_dtype=None: LayeredDtNet(
        V, s, d, width=width, matmul_dtype=matmul_dtype)
    try:
        ly.train_and_eval("L2", seed, dev, chunk_t=32, chunk_t12=8, tag=TAG)
    finally:
        ly.LayeredCircuitNet = _Base
    net, vocab = load_dt(seed, dev)
    after_training(net, vocab, dev, seed, f"L2dt_s{seed}", f"timing_L2dt_s{seed}.json")


def cmd_timing_l2(seed, dev):
    """The plain L2 network of this seed, stepped through every silent character (S = 4) as Gemini's probe did."""
    rm.set_data("turns12")
    vocab = rm.vocab_of_text()
    path = ly.ckpt_path("L2", "turns12", seed)
    saved = torch.load(path, map_location=dev, weights_only=False)
    net = _Base("L2", vocab.size, seed, dev, width=saved["W"])
    net.load_state_dict(saved["model"])
    net.eval()
    tm.TimingStepper = LayeredTimingStepper
    after_training(net, vocab, dev, seed, f"L2_s{seed}_normal", f"timing_L2_s{seed}.json")


# ------------------------------------------------------------------------------------ marks and digest
def conversation_marks(ev):
    ok = dict(M1=ev["M1"] >= 75.0, M2=ev["M2"] >= 50.0 and ev["M2"] >= 3 * ev["M2_ctrl"], C1=ev["C1"] >= 90.0,
              T1=ev["T1"] >= 50.0 and ev["T1"] >= 3 * ev["T1_ctrl"],
              S1=ev["S1_words"] >= 90.0 and ev["S1_fin"] >= 90.0,
              S2_naming=ev["S2_in"] >= 0.5 * ev["S2_fresh"], S2_loops=ev["loops"] <= 10.0)
    return ok


def timing_row(res):
    p = res["pauses"]
    return ({ps: (p[f"{ps}s"]["new_pairing_named_pct"], p[f"{ps}s"]["followup_named_pct"]) for ps in PAUSES}
            | {"slow": res["slow_typing"]["new_pairing_named_pct"],
               "rounds": [r["names_subject_pct"] for r in res.get("session60_plain256", [])]})


def digest():
    lines = ["L2-dt: THE LAYERED TWO-GATE CIRCUIT WITH H-dt'S TREATMENT OF TIME (l2_dt.py; pass_marks_l2dt.txt)",
             "", "Conversation marks after the 12-turn stage (layered.eval_stage, as for L2):",
             "seed | M1     M2/ctrl      C1     new subj  T1/ctrl      S2 in/fresh (ratio)  loops  S1 words/fin | "
             "held-out | marks missed"]
    d1, d2 = {}, {}
    for seed in (1, 2, 3):
        p = OUT / f"layered_{TAG}L2_s{seed}.json"
        if not p.exists():
            lines.append(f"{seed}    | not finished")
            continue
        st = json.loads(p.read_text(encoding="utf-8"))["stages"]
        if "turns12" not in st:
            lines.append(f"{seed}    | 12-turn stage not finished")
            continue
        ev = st["turns12"]["eval"]
        hb = st["turns12"]["history"][-1]["held_out_bits"] if st["turns12"]["history"] else float("nan")
        ok = conversation_marks(ev)
        d1[seed] = all(ok.values())
        lines.append(f"{seed}    | {ev['M1']:5.1f}  {ev['M2']:5.1f}/{ev['M2_ctrl']:4.2f}  {ev['C1']:5.1f}  "
                     f"{ev['new_subj']:5.1f}     {ev['T1']:5.1f}/{ev['T1_ctrl']:4.2f}   {ev['S2_in']:5.1f}/{ev['S2_fresh']:5.1f} "
                     f"({ev['S2_ratio']:5.1f}%)  {ev['loops']:5.2f}  {ev['S1_words']:5.1f}/{ev['S1_fin']:5.1f} | "
                     f"{hb:.4f}   | {[k for k, v in ok.items() if not v] or 'none'}")
    lines += ["", "timing.py's card: naming the subject of a new pairing / of a follow-up after each pause (%), slow typing,",
              "and Y1's 60-turn session (naming by round of 12 turns). L2 = the plain network stepped through every silence.",
              "net    seed |   0 s        1 s        5 s        20 s       60 s     | slow  | 60-turn rounds"]
    for seed in (1, 2, 3):
        rows = []
        q = OUT / f"timing_L2_s{seed}.json"
        if seed == 1:
            rows.append(("L2", L2_S1_TIMING | {"rounds": []}, " (this PC, Gemini)"))
        elif q.exists():
            rows.append(("L2", timing_row(json.loads(q.read_text(encoding="utf-8"))), ""))
        q = OUT / f"timing_L2dt_s{seed}.json"
        if q.exists():
            r = timing_row(json.loads(q.read_text(encoding="utf-8")))
            rows.append(("L2-dt", r, ""))
            d2[seed] = r[60][0] >= r[0][0] - 5.0 and r[60][1] >= r[0][1] - 5.0
        for name, r, note in rows:
            lines.append(f"{name:6s} {seed}    | " + "  ".join(f"{r[ps][0]:4.1f}/{r[ps][1]:4.1f}" for ps in PAUSES)
                         + f" | {r['slow']:5.1f} | {' '.join(f'{v:5.1f}' for v in r['rounds'])}{note}")
    lines.append("")
    for seed in (1, 2, 3):
        a = "passes" if d1.get(seed) else ("fails" if seed in d1 else "not judged")
        b = "passes" if d2.get(seed) else ("fails" if seed in d2 else "not judged")
        lines.append(f"seed {seed}: D1 (conversation marks) {a}; D2 (60 s within 5 points of 0 s) {b}")
    if len(d1) == 3 and len(d2) == 3:
        lines.append(f"L2-dt: {'PASS' if all(d1.values()) and all(d2.values()) else 'FAIL'} "
                     "(predictions: D1 60%, D2 80%, both 50%)")
    else:
        lines.append("L2-dt: not judged yet")
    text = "\n".join(lines) + "\n"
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

    # 1. compress() is timing.HDeltaT.compress_batch
    worst, n_sil = 0.0, 0
    same = True
    hd = tm.HDeltaT(V, 1, "cpu")
    for u in range(3):
        x, y, m = (torch.from_numpy(a) for a in rm.make_batch(runs3.batch(1, u, 32), None, NL, False))
        a, b = hd.compress_batch(x, y, m), compress(x, y, m)
        same = same and all(torch.equal(a[i], b[i]) for i in (0, 2, 3))
        worst = max(worst, float((a[1] - torch.log(b[1].double() + 1.0).float()).abs().max()))
        n_sil += int((x < 0).sum())
    ck(same and worst < 1e-6 and n_sil > 0,
       f"compress() equals HDeltaT.compress_batch on 96 runs with {n_sil} silent characters (largest gap {worst:.1e})")

    # 2. one character at a time (silences counted, not stepped) = training's all-at-once logits, past 256 notes
    net = LayeredDtNet(V, 5, dev, width=100)       # layer 3 holds key, value and query: width >= 96
    with torch.no_grad():                       # a trained-looking spread of gains so the elapsed-time input matters
        net.dt_gain.fill_(1.0)
    x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs12.batch(1, 0, 3), None, NL, False))
    xc, ksil, yc, mc = compress(x, y, m)
    long_enough = int((x >= 0).sum(1).max()) > rm.NOTES + 20
    for S, dtype, tol in ((4, torch.float64, 1e-9), (2, torch.float64, 1e-9), (4, torch.float32, 1e-3)):
        dt = talk.CHAR_S / S
        with torch.no_grad():
            lg = net.seq_forward_dt(xc, ksil, S, dt, dtype=dtype)
            P = net.physical(dtype)
            st = net.start(x.shape[0], dtype=dtype)
            pos = [0] * x.shape[0]
            worst = 0.0
            for t in range(x.shape[1]):
                st = net.char(st, x[:, t], S, dt, P)
                lt = net.logits(st)
                for r in torch.nonzero(x[:, t] >= 0)[:, 0].tolist():
                    worst = max(worst, float((lt[r] - lg[r, pos[r]]).abs().max()))
                    pos[r] += 1
        ck(worst < tol and long_enough,
           f"S={S} {str(dtype)[6:]}: stepping matches the all-at-once logits on 3 twelve-turn runs "
           f"({sum(pos)} heard characters, longest {int((x >= 0).sum(1).max())} > 256 notes; largest gap {worst:.1e})")

    # 3. remember.Stepper and timing.TimingStepper drive it identically (characters, silences, waiting rows)
    B, T = 6, 150
    g = torch.Generator(device="cpu").manual_seed(3)
    chars = torch.randint(0, V, (T, B), generator=g)
    chars[torch.rand(T, B, generator=g) < 0.35] = rm.SIL
    masks = torch.rand(T, B, generator=g) < 0.85
    sa, sb = tm.TimingStepper(net, B, dev), rm.Stepper(net, B, dev)
    worst = 0.0
    for t in range(T):
        sa.feed(chars[t].to(dev), masks[t].to(dev))
        sb.feed(chars[t].to(dev), masks[t].to(dev))
        if t % 10 == 9:
            sa.silence(7)
            sb.silence(7)
        worst = max(worst, float((sa.logits() - sb.logits()).abs().max()))
    ck(worst < 1e-6, f"remember.Stepper and timing.TimingStepper agree (largest logit gap {worst:.1e})")

    # 4. a pause holds everything; only the elapsed-time input of the next character differs
    st = rm.Stepper(net, 2, dev)
    rm.feed_question(st, vocab, ["what is a cat?"] * 2, dev, 0)
    before = {k: v.clone() for k, v in st.st.items()}
    st.silence(3000)
    held = all(torch.equal(before[k], st.st[k]) for k in before if k != "pend")
    ck(held and int(st.st["pend"][0]) == 3000, "60 s of silence changes no voltage, note or pointer (3000 counted)")
    a_ch = torch.full((2,), int(vocab.encode("A")[0]), dtype=torch.long, device=dev)
    st.feed(a_ch)
    st2 = rm.Stepper(net, 2, dev)
    rm.feed_question(st2, vocab, ["what is a cat?"] * 2, dev, 0)
    st2.silence(50)
    st2.feed(a_ch)
    gap = float((st.logits() - st2.logits()).abs().max())
    ck(int(st.st["pend"][0]) == 0 and gap > 0.0,
       f"the next character steps with the elapsed time (logits after 60 s vs 1 s differ by up to {gap:.2e})")

    # 5. the full-size network: size against L2, a finite loss and a gradient into dt_gain at S = 2 and 4
    full = LayeredDtNet(V, 1, dev)
    l2 = _Base("L2", V, 1, dev)
    n_dt, n_l2 = full.active_trainable_count(), l2.active_trainable_count()
    ck(0 < n_dt - n_l2 < 0.002 * n_l2, f"active trainable {n_dt:,} against L2's {n_l2:,} (+{n_dt - n_l2:,})")
    x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs3.batch(1, 0, 16), None, NL, False))
    for S in (2, 4):
        full.zero_grad(set_to_none=True)
        loss = full.seq_loss(x, y, m, S, talk.CHAR_S / S, ckpt=True)
        loss.backward()
        gdt = full.dt_gain.grad
        ck(bool(torch.isfinite(loss)) and gdt is not None and bool(torch.isfinite(gdt)) and float(gdt.abs()) > 0,
           f"S={S}: loss {float(loss.detach()):.3f} bits, gradient into dt_gain {float(gdt):.2e}")

    # 6. layered.train_and_eval builds L2-dt when told to, and its results go to results/l2_dt
    ly.OUT = OUT
    ly.LayeredCircuitNet = lambda arm, V_, s, d, width=None, matmul_dtype=None: LayeredDtNet(
        V_, s, d, width=width, matmul_dtype=matmul_dtype)
    built = ly.LayeredCircuitNet("L2", V, 1, dev, matmul_dtype=None)
    ly.LayeredCircuitNet = _Base
    ck(isinstance(built, LayeredDtNet) and ly.ckpt_path("L2", "turns12", 1, TAG).name == "layered_turns12_dt_L2_s1.pt"
       and OUT.name == "l2_dt", "train_and_eval builds L2-dt; networks layered_<stage>_dt_L2_s<seed>.pt; results/l2_dt")

    print(f"selftest {'PASS' if not fails else 'FAIL'}", flush=True)
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "timing_l2", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    if a.cmd == "train":
        cmd_train(a.seed, dev)
    elif a.cmd == "timing_l2":
        cmd_timing_l2(a.seed, dev)
    else:
        digest()
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
