"""Eval-only analog hardware tolerance & weight quantization probe (A3/Y5 of proposal_before_v1.md; 12 Dec 2026).
Imports remember.py and layered.py unchanged (zero edits to either file!).

Evaluates trained conversation checkpoints without retraining:
  - Layered L2 seed 1 (layered_turns12_L2_s1.pt — 7/7 PASS champion)
  - Circuit E seed 1  (remember_turns12_g_E_s1.pt)
  - GRU H seed 1      (remember_turns12_H_s1.pt)

Fault conditions (each averaged over 3 random hardware draws on new-pairing M2 naming & C1 real words):
  - clean (0%)
  - conductance / weight mismatch: 5%, 10%, 20% multiplicative Gaussian
  - capacitor spread (circuits): 10%, 20% multiplicative Gaussian
  - comparator threshold offset (circuits): 10 mV, 20 mV (0.01 V, 0.02 V on [0, 1] V)
  - weight quantization: 6-bit, 4-bit
  - combined Y5 corner: 10% mismatch + 6-bit weights (+ 10% C spread + 10 mV offset for circuits)

Usage (from lane_bench/):
  python -I -B -u probes_10_11_dec/analog_tolerance_eval.py [--gpu-mem-gb 2.0]
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import layered as ly  # noqa: E402
import remember as rm  # noqa: E402

OUT = HERE / "results" / "analog_tolerance"


def quant_pos_lin(x, bits):
    """Fair per-matrix linear quantization on [0, max(x)] (analogous to GRU's per-matrix symmetric quantization)."""
    levels = (1 << bits) - 1
    xmax = x.max().clamp_min(1e-8)
    return torch.round((x / xmax).clamp(0.0, 1.0) * levels) / levels * xmax


def quant_pos_log(x, bits, floor=1e-5):
    """Log-scale quantization over [floor, max(x)] (A3 proposal: memristor/transistor width log grid)."""
    levels = (1 << bits) - 1
    xmax = x.max().clamp_min(floor * 10.0)
    lo = math.log(floor)
    hi = float(torch.log(xmax).item())
    u = (torch.log(x.clamp_min(floor)) - lo) / max(hi - lo, 1e-6)
    uq = torch.round(u.clamp(0.0, 1.0) * levels) / levels
    xq = torch.exp(lo + uq * (hi - lo))
    return torch.where(x <= floor * 1.01, torch.zeros_like(x), xq)


def quant_sym(x, bits):
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().max().clamp_min(1e-8) / qmax
    return torch.round((x / scale).clamp(-qmax, qmax)) * scale


def inv_sig(p):
    p = p.clamp(1e-6, 1.0 - 1e-6)
    return torch.log(p / (1.0 - p))


@torch.no_grad()
def perturb_L2(net, rng, mismatch=0.0, cap_spread=0.0, thr_mv=0.0, bits=0, log_q=False):
    """Apply physical analog faults in-place to a cloned LayeredCircuitNet L2."""
    for lay in (net.L1, net.L2, net.L3, net.L4, net.Lout):
        for w_param in (lay.w_up, lay.w_dn):
            g = torch.sigmoid(w_param) * lay.mask.to(w_param.dtype)
            if mismatch > 0.0:
                noise = torch.from_numpy(rng.normal(1.0, mismatch, g.shape).astype(np.float32)).to(g.device)
                g = (g * noise.clamp(min=0.0)).clamp(0.0, 1.0)
            if bits > 0:
                g = quant_pos_log(g, bits) if log_q else quant_pos_lin(g, bits)
            w_param.copy_(inv_sig(g))
        if cap_spread > 0.0:
            if lay.log_cap:
                C = lay.cap_lo * torch.exp(torch.sigmoid(lay.c) * lay.log_span)
                noise = torch.from_numpy(rng.normal(1.0, cap_spread, C.shape)).to(C.device, C.dtype)
                C2 = (C * noise.clamp(min=0.1)).clamp(lay.cap_lo * 1.001, lay.cap_hi * 0.999)
                u = torch.log(C2 / lay.cap_lo) / lay.log_span
                lay.c.copy_(inv_sig(u))
            else:
                C = lay.cap_lo + (lay.cap_hi - lay.cap_lo) * torch.sigmoid(lay.c)
                noise = torch.from_numpy(rng.normal(1.0, cap_spread, C.shape)).to(C.device, C.dtype)
                C2 = (C * noise.clamp(min=0.1)).clamp(lay.cap_lo * 1.001, lay.cap_hi * 0.999)
                u = (C2 - lay.cap_lo) / (lay.cap_hi - lay.cap_lo)
                lay.c.copy_(inv_sig(u))
    if thr_mv > 0.0:
        dv = thr_mv / 1000.0
        for ga, gb in zip(net.gate_a, net.gate_b):
            off = torch.from_numpy(rng.normal(0.0, dv, gb.shape)).to(gb.device, gb.dtype)
            gb.add_(-ga * off)


@torch.no_grad()
def perturb_E(net, rng, mismatch=0.0, cap_spread=0.0, thr_mv=0.0, bits=0, log_q=False):
    """Apply physical analog faults in-place to a cloned CircuitNet E."""
    gc = net.lm.gc
    for w_param in (gc.w_up, gc.w_dn):
        g = torch.sigmoid(w_param)
        if mismatch > 0.0:
            noise = torch.from_numpy(rng.normal(1.0, mismatch, g.shape).astype(np.float32)).to(g.device)
            g = (g * noise.clamp(min=0.0)).clamp(0.0, 1.0)
        if bits > 0:
            g = quant_pos_log(g, bits) if log_q else quant_pos_lin(g, bits)
        w_param.copy_(inv_sig(g))
    if cap_spread > 0.0:
        C = gc.cap_min + (gc.cap_max - gc.cap_min) * torch.sigmoid(gc.c)
        noise = torch.from_numpy(rng.normal(1.0, cap_spread, C.shape)).to(C.device, C.dtype)
        lo = gc.cap_min * 1.001
        hi = torch.full_like(C, gc.cap_max * 0.999)
        C2 = torch.minimum(torch.maximum(C * noise.clamp(min=0.1), lo), hi)
        u = (C2 - gc.cap_min) / (gc.cap_max - gc.cap_min).clamp_min(1e-8)
        gc.c.copy_(inv_sig(u))
    if thr_mv > 0.0:
        dv = thr_mv / 1000.0
        off = torch.from_numpy(rng.normal(0.0, dv, gc.b.shape)).to(gc.b.device, gc.b.dtype)
        gc.b.add_(-gc.a * off)


@torch.no_grad()
def perturb_H(net, rng, mismatch=0.0, bits=0):
    """Apply multiplicative weight mismatch and/or symmetric quantization to a cloned GRUNet H."""
    for name, p in net.named_parameters():
        if p.dim() < 2:
            continue
        w = p.data.clone()
        if mismatch > 0.0:
            noise = torch.from_numpy(rng.normal(1.0, mismatch, w.shape).astype(np.float32)).to(w.device)
            w = w * noise
        if bits > 0:
            w = quant_sym(w, bits)
        p.data.copy_(w)


@torch.no_grad()
def score_model(net, vocab, T_p, dev, seed=1):
    mk = lambda B: rm.Stepper(net, B, dev)  # noqa: E731
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    got = rm.generate(mk, vocab, [q["q"] for q in T_p], dev, gen)
    m2 = rm.pct([an.mentions(a, q["words"]) for a, q in zip(got, T_p)])
    c1 = rm.real_words_pct(got)
    return m2, c1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-mem-gb", type=float, default=2.0)
    ap.add_argument("--draws", type=int, default=3)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))

    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    T_p = [q for q in tests if q["set"] == "new pairing"]

    # Load all three models cleanly
    rm.set_data("turns12")
    ck_l2 = ly.ckpt_path("L2", "turns12", 1)
    sv_l2 = torch.load(ck_l2, map_location=dev, weights_only=False)
    net_l2 = ly.LayeredCircuitNet("L2", vocab.size, 1, dev, width=sv_l2["W"])
    net_l2.load_state_dict(sv_l2["model"])
    net_l2.eval()

    rm.TAG = "turns12_g_"
    net_e, _, _ = rm.load("E", 1, dev)
    net_e.eval()

    rm.TAG = "turns12_"
    net_h, _, _ = rm.load("H", 1, dev)
    net_h.eval()

    conditions = [
        ("clean",             dict(mismatch=0.0,  cap_spread=0.0,  thr_mv=0.0,  bits=0, log_q=False)),
        ("mismatch_5pct",     dict(mismatch=0.05, cap_spread=0.0,  thr_mv=0.0,  bits=0, log_q=False)),
        ("mismatch_10pct",    dict(mismatch=0.10, cap_spread=0.0,  thr_mv=0.0,  bits=0, log_q=False)),
        ("mismatch_20pct",    dict(mismatch=0.20, cap_spread=0.0,  thr_mv=0.0,  bits=0, log_q=False)),
        ("cap_10pct",         dict(mismatch=0.0,  cap_spread=0.10, thr_mv=0.0,  bits=0, log_q=False)),
        ("cap_20pct",         dict(mismatch=0.0,  cap_spread=0.20, thr_mv=0.0,  bits=0, log_q=False)),
        ("thr_10mV",          dict(mismatch=0.0,  cap_spread=0.0,  thr_mv=10.0, bits=0, log_q=False)),
        ("thr_20mV",          dict(mismatch=0.0,  cap_spread=0.0,  thr_mv=20.0, bits=0, log_q=False)),
        ("quant_6bit_lin",    dict(mismatch=0.0,  cap_spread=0.0,  thr_mv=0.0,  bits=6, log_q=False)),
        ("quant_6bit_log",    dict(mismatch=0.0,  cap_spread=0.0,  thr_mv=0.0,  bits=6, log_q=True)),
        ("quant_4bit_lin",    dict(mismatch=0.0,  cap_spread=0.0,  thr_mv=0.0,  bits=4, log_q=False)),
        ("quant_4bit_log",    dict(mismatch=0.0,  cap_spread=0.0,  thr_mv=0.0,  bits=4, log_q=True)),
        ("Y5_10pct_6bit",     dict(mismatch=0.10, cap_spread=0.0,  thr_mv=0.0,  bits=6, log_q=True)),
        ("full_corner_10",    dict(mismatch=0.10, cap_spread=0.10, thr_mv=10.0, bits=6, log_q=True)),
    ]

    out = dict(draws=o.draws, n_questions=len(T_p), results={})
    t0 = time.perf_counter()

    for mname, base_net, pfn, is_circ in (
        ("L2_s1", net_l2, perturb_L2, True),
        ("E_s1",  net_e,  perturb_E,  True),
        ("H_s1",  net_h,  perturb_H,  False),
    ):
        print(f"\n=== Analog Tolerance: {mname} ===", flush=True)
        base_sd = copy.deepcopy(base_net.state_dict())
        mres = {}
        clean_m2 = None
        for cname, kw in conditions:
            if not is_circ and (kw["cap_spread"] > 0 or kw["thr_mv"] > 0 or cname in ("quant_6bit_log", "quant_4bit_log")):
                continue
            nd = 1 if cname in ("clean", "quant_6bit_lin", "quant_6bit_log", "quant_4bit_lin", "quant_4bit_log") else o.draws
            m2s, c1s = [], []
            for d in range(nd):
                base_net.load_state_dict(base_sd)
                rng = np.random.default_rng(12000 + d * 97)
                if cname != "clean":
                    if is_circ:
                        pfn(base_net, rng, **kw)
                    else:
                        pfn(base_net, rng, mismatch=kw["mismatch"], bits=kw["bits"])
                m2, c1 = score_model(base_net, vocab, T_p, dev, seed=1)
                m2s.append(m2); c1s.append(c1)
            m2_mean = round(float(np.mean(m2s)), 2)
            c1_mean = round(float(np.mean(c1s)), 2)
            if cname == "clean":
                clean_m2 = m2_mean
            keep = round(100.0 * m2_mean / max(1e-6, clean_m2), 1)
            mres[cname] = dict(M2_mean=m2_mean, M2_draws=m2s, C1_mean=c1_mean, keep_pct_of_clean=keep)
            print(f"  {cname:16s}: M2={m2_mean:5.2f}% ({keep:5.1f}% of clean)  C1={c1_mean:5.2f}%", flush=True)
        base_net.load_state_dict(base_sd)
        out["results"][mname] = mres

    out["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analog_tolerance_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nDONE in {out['seconds']}s\nexit=0", flush=True)


if __name__ == "__main__":
    main()
