"""Gauntlet M4: Analog Silicon & Memristor Tolerance Evaluation for Circuit-Native Memory (12 December 2026).

Tests BOTH static silicon process variation AND dynamic plastic memristor non-idealities on trained native memory
circuits (M2 DeltaCMOS / HopfieldEngram / DGMem / CascadeCMOS and M3 DeltaCMOSLM):
  1. Clean baseline (FP32 exact)
  2. Static conductance mismatch: 5% and 10% multiplicative Gaussian mismatch on all static weights/conductances
  3. Capacitor spread: 10% multiplicative spread on RC capacitances (core.c / L1..Lout c)
  4. Comparator offset: +/-10 mV threshold offset on CMOS rising/falling gates (b_r, b_f / gate_b)
  5. 6-bit linear/log static weight quantization
  6. Combined physical chip stress (5% mismatch + 10% cap spread + 10 mV offset)
  7. Plastic memristor write-noise (5% and 10% cycle-to-cycle RRAM/PCM variability on every synaptic write!)
  8. Plastic memristor state quantization (6-bit = 64 levels & 4-bit = 16 levels on M / K, V / M_up, M_dn!)

Usage (from lane_bench/):
  python -I -B -u probes_10_11_dec/native_mem_analog_eval.py --mode m2 --arm DeltaCMOS --scale 2 --seed 1
  python -I -B -u probes_10_11_dec/native_mem_analog_eval.py --mode m3 --seed 1
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LANE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LANE))

CK_DIR = Path.home() / "Documents" / "data" / "native_memory"
OUT_DIR = LANE / "results" / "native_memory" / "m4_analog"


def _quantize_tensor(t, bits):
    levels = (1 << bits) - 1
    lo, hi = float(t.min()), float(t.max())
    if hi - lo < 1e-8:
        return t
    q = torch.round((t - lo) / (hi - lo) * levels) / levels * (hi - lo) + lo
    return q


def _perturb_model(net, mode, cfg, seed=101):
    """Apply physical silicon process variation to a deep-copied model."""
    m = copy.deepcopy(net)
    g = torch.Generator(device=next(m.parameters()).device).manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            # 1. Static conductance / weight mismatch (multiplicative in physical conductance or weight space)
            if cfg.get("mismatch", 0.0) > 0:
                sig = cfg["mismatch"]
                if any(k in name for k in ("w_up", "w_dn", "w_bias", "w_leak")):
                    # Physical conductance G = sigmoid(w) -> G' = clamp(G * (1 + eps), 1e-5, 1-1e-5)
                    G = torch.sigmoid(p)
                    eps = torch.empty_like(G).normal_(0.0, sig, generator=g)
                    Gn = (G * (1.0 + eps)).clamp(1e-5, 1.0 - 1e-5)
                    p.copy_(torch.log(Gn / (1.0 - Gn)))
                elif name.endswith(".weight"):
                    eps = torch.empty_like(p).normal_(0.0, sig, generator=g)
                    p.mul_(1.0 + eps)
            # 2. Capacitor spread (10% multiplicative in physical C)
            if cfg.get("cap_spread", 0.0) > 0 and (name.endswith(".c") or name in ("c_in", "c_lane")):
                # Perturb logit equivalent to ~10% C spread
                p.add_(torch.empty_like(p).normal_(0.0, cfg["cap_spread"] * 0.5, generator=g))
            # 3. Comparator threshold offset (10 mV on gate thresholds -> db = -a * dV)
            if cfg.get("comp_mv", 0.0) > 0 and any(k in name for k in ("b_r", "b_f", "gate_b")):
                dv = cfg["comp_mv"] / 1000.0
                # Typical gate slope |a| ~ 9 -> delta_b ~ 9 * dv
                p.add_(torch.empty_like(p).normal_(0.0, 9.0 * dv, generator=g))
            # 4. Static weight quantization (6-bit)
            if cfg.get("q_bits", 0) > 0 and (any(k in name for k in ("w_up", "w_dn")) or name.endswith(".weight")):
                if any(k in name for k in ("w_up", "w_dn")):
                    G = _quantize_tensor(torch.sigmoid(p), cfg["q_bits"]).clamp(1e-5, 1.0 - 1e-5)
                    p.copy_(torch.log(G / (1.0 - G)))
                else:
                    p.copy_(_quantize_tensor(p, cfg["q_bits"]))
    return m


def _wrap_plastic_nonideal(net, mem_noise=0.0, mem_bits=0, seed=777):
    """Wrap net.beat() to inject real RRAM/PCM write noise and/or state quantization into plastic synapses!"""
    if mem_noise <= 0.0 and mem_bits <= 0:
        return net
    orig_beat = net.beat
    dev = next(net.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)

    def _q_mem(T, lo, hi, bits):
        lv = (1 << bits) - 1
        return torch.round(((T.clamp(lo, hi) - lo) / (hi - lo)) * lv) / lv * (hi - lo) + lo

    def noisy_beat(st, x, n_sub, dt_override=None):
        st_new = orig_beat(st, x, n_sub, dt_override=dt_override)
        for key in ("M", "W1", "W2", "W3", "K", "V", "M_up", "M_dn"):
            if key in st_new:
                t0, t1 = st[key], st_new[key]
                delta = t1 - t0
                if mem_noise > 0.0 and float(delta.abs().max()) > 1e-7:
                    eps = torch.empty_like(delta).normal_(0.0, mem_noise, generator=gen)
                    t1 = t0 + delta * (1.0 + eps)
                if mem_bits > 0:
                    lo, hi = (0.0, 1.0) if key in ("V", "M_up", "M_dn") else (-4.0, 4.0)
                    t1 = _q_mem(t1, lo, hi, mem_bits)
                st_new[key] = t1
        return st_new

    net.beat = noisy_beat
    return net


@torch.no_grad()
def eval_m2_analog(arm, scale, seed, dev):
    import native_mem_m2 as m2
    ck = CK_DIR / f"m2_{arm}_x{scale}_s{seed}.pt"
    assert ck.exists(), f"Missing checkpoint {ck}"
    net = m2.build_m2(arm, scale, seed, dev).to(dev)
    net.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)["model"])
    net.eval()
    task = m2.M2Task(dev)
    n_test = 16 if scale == 1 else 32

    conds = [
        ("clean", dict()),
        ("mismatch_5pct", dict(mismatch=0.05)),
        ("mismatch_10pct", dict(mismatch=0.10)),
        ("cap_spread_10pct", dict(cap_spread=0.10)),
        ("comp_offset_10mV", dict(comp_mv=10.0)),
        ("static_6bit", dict(q_bits=6)),
        ("combined_chip", dict(mismatch=0.05, cap_spread=0.10, comp_mv=10.0)),
        ("rram_write_noise_5pct", dict(mem_noise=0.05)),
        ("rram_write_noise_10pct", dict(mem_noise=0.10)),
        ("memristor_6bit_state", dict(mem_bits=6)),
        ("memristor_4bit_state", dict(mem_bits=4)),
        ("full_analog_memristor_chip", dict(mismatch=0.05, cap_spread=0.10, comp_mv=10.0, mem_noise=0.05, mem_bits=6)),
    ]
    out = dict(mode="m2", arm=arm, scale=scale, seed=seed, n_facts=n_test, results={})
    print(f"=== M4 Analog Silicon + Memristor Tolerance: M2 {arm} x{scale} s{seed} (HELD N={n_test}) ===", flush=True)
    for cname, cfg in conds:
        reps = 3 if (cfg.get("mismatch", 0) or cfg.get("cap_spread", 0) or cfg.get("comp_mv", 0) or cfg.get("mem_noise", 0)) else 1
        recs, ows, aucs, fgs = [], [], [], []
        for r in range(reps):
            m = _perturb_model(net, "m2", cfg, seed=500 + r * 37)
            m = _wrap_plastic_nonideal(m, mem_noise=cfg.get("mem_noise", 0.0), mem_bits=cfg.get("mem_bits", 0), seed=900 + r * 19)
            ev = m2.eval_m2_cond(m, task, n_test, n_overwrite=3, busy_beats=40, held_keys=True, n_episodes=128, seed_off=333)
            recs.append(ev["recall_pct"]); ows.append(ev["overwrite_new_pct"])
            aucs.append(ev["fam_auroc"]); fgs.append(ev["fg_1back_pct"])
        row = dict(
            recall_pct=round(float(np.mean(recs)), 2),
            overwrite_new_pct=round(float(np.mean(ows)), 2),
            fam_auroc=round(float(np.mean(aucs)), 4),
            fg_1back_pct=round(float(np.mean(fgs)), 2),
        )
        out["results"][cname] = row
        print(f"  {cname:28s}: recall={row['recall_pct']:6.2f}%  ow_new={row['overwrite_new_pct']:6.2f}%  "
              f"auc={row['fam_auroc']:.4f}  fg={row['fg_1back_pct']:6.2f}%", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"analog_m2_{arm}_x{scale}_s{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _wrap_m3_plastic_nonideal(net, mem_noise=0.0, mem_bits=0, seed=777):
    """Wrap DeltaCMOSLM.char() to inject real RRAM/PCM write noise & state quantization into M_ctx and M_sp!"""
    if mem_noise <= 0.0 and mem_bits <= 0:
        return net
    orig_char = net.char
    dev = next(net.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)

    def _q_mem(T, lo, hi, bits):
        lv = (1 << bits) - 1
        return torch.round(((T.clamp(lo, hi) - lo) / (hi - lo)) * lv) / lv * (hi - lo) + lo

    def noisy_char(st, ch, S, dt, P, ckpt=False):
        st_new = orig_char(st, ch, S, dt, P, ckpt=ckpt)
        for key in ("M_ctx", "M_sp"):
            t0, t1 = st[key], st_new[key]
            delta = t1 - t0
            if mem_noise > 0.0 and float(delta.abs().max()) > 1e-7:
                eps = torch.empty_like(delta).normal_(0.0, mem_noise, generator=gen)
                t1 = t0 + delta * (1.0 + eps)
            if mem_bits > 0:
                lo, hi = (-2.0, 2.0) if key == "M_sp" else (-4.0, 4.0)
                t1 = _q_mem(t1, lo, hi, mem_bits)
            st_new[key] = t1
        return st_new

    net.char = noisy_char
    return net


@torch.no_grad()
def eval_m3_analog(seed, dev):
    import native_mem_lm as nm
    import remember as rm
    import answer as an
    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    ck = nm.ckpt_path("turns12", seed)
    assert ck.exists(), f"Missing M3 checkpoint {ck}"
    sv = torch.load(ck, map_location=dev, weights_only=False)
    net = nm.DeltaCMOSLM(vocab.size, seed, dev, width=sv.get("W", 236))
    net.load_state_dict(sv["model"])
    net.eval()
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    T_p = [q for q in tests if q["set"] == "new pairing"]
    T_s = [q for q in tests if q["set"] == "new subject"]

    conds = [
        ("clean", dict()),
        ("mismatch_5pct", dict(mismatch=0.05)),
        ("mismatch_10pct", dict(mismatch=0.10)),
        ("cap_spread_10pct", dict(cap_spread=0.10)),
        ("comp_offset_10mV", dict(comp_mv=10.0)),
        ("static_6bit", dict(q_bits=6)),
        ("combined_chip", dict(mismatch=0.05, cap_spread=0.10, comp_mv=10.0)),
        ("rram_write_noise_5pct", dict(mem_noise=0.05)),
        ("rram_write_noise_10pct", dict(mem_noise=0.10)),
        ("memristor_6bit_state", dict(mem_bits=6)),
        ("memristor_4bit_state", dict(mem_bits=4)),
        ("full_analog_memristor_chip", dict(mismatch=0.05, cap_spread=0.10, comp_mv=10.0, mem_noise=0.05, mem_bits=6)),
    ]
    out = dict(mode="m3", arm="DeltaCMOSLM", seed=seed, results={})
    print(f"=== M4 Analog Silicon + RRAM Tolerance: M3 DeltaCMOSLM s{seed} ===", flush=True)
    for cname, cfg in conds:
        m = _perturb_model(net, "m3", cfg, seed=601)
        m = _wrap_m3_plastic_nonideal(m, mem_noise=cfg.get("mem_noise", 0.0), mem_bits=cfg.get("mem_bits", 0), seed=950)
        mk = lambda B, mod=m: nm.NativeStepper(mod, B, dev, an.ANSWER_TEMP)  # noqa: E731
        gen = torch.Generator(device=dev).manual_seed(9100 + seed)
        got_p = rm.generate(mk, vocab, [q["q"] for q in T_p], dev, gen)
        got_s = rm.generate(mk, vocab, [q["q"] for q in T_s], dev, gen)
        row = dict(
            M2_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_p, T_p)]),
            C1_pct=rm.real_words_pct(got_p),
            new_subj_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_s, T_s)]),
        )
        out["results"][cname] = row
        print(f"  {cname:28s}: M2={row['M2_pct']:5.1f}%  C1={row['C1_pct']:5.1f}%  new_subj={row['new_subj_pct']:5.1f}%", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"analog_m3_DeltaCMOSLM_s{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


@torch.no_grad()
def eval_m1_analog(seed, dev):
    import native_mem_m1 as m1
    import native_mem_m1_atp as m1a
    import seal
    task = seal.SealTask(dev)
    ck = CK_DIR / f"m1atp_AChThetaDeltaCMOS_s{seed}.pt"
    assert ck.exists(), f"Missing M1 checkpoint {ck}"
    net = m1a.AChThetaDeltaCMOS(task.n_in, task.n_out, seed, dev).to(dev)
    net.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)["model"])
    net.eval()

    conds = [
        ("clean", dict()),
        ("mismatch_5pct", dict(mismatch=0.05)),
        ("mismatch_10pct", dict(mismatch=0.10)),
        ("cap_spread_10pct", dict(cap_spread=0.10)),
        ("comp_offset_10mV", dict(comp_mv=10.0)),
        ("static_6bit", dict(q_bits=6)),
        ("combined_chip", dict(mismatch=0.05, cap_spread=0.10, comp_mv=10.0)),
        ("rram_write_noise_5pct", dict(mem_noise=0.05)),
        ("rram_write_noise_10pct", dict(mem_noise=0.10)),
        ("memristor_6bit_state", dict(mem_bits=6)),
        ("memristor_4bit_state", dict(mem_bits=4)),
        ("full_analog_memristor_chip", dict(mismatch=0.05, cap_spread=0.10, comp_mv=10.0, mem_noise=0.05, mem_bits=6)),
    ]
    out = dict(mode="m1", arm="AChThetaDeltaCMOS", seed=seed, results={})
    print(f"=== M4 Analog Silicon + RRAM Tolerance: M1 AChThetaDeltaCMOS s{seed} ===", flush=True)
    for cname, cfg in conds:
        reps = 3 if (cfg.get("mismatch", 0) or cfg.get("cap_spread", 0) or cfg.get("comp_mv", 0) or cfg.get("mem_noise", 0)) else 1
        t0s, t2s, t4s = [], [], []
        for r in range(reps):
            m = _perturb_model(net, "m1", cfg, seed=400 + r * 31)
            m = _wrap_plastic_nonideal(m, mem_noise=cfg.get("mem_noise", 0.0), mem_bits=cfg.get("mem_bits", 0), seed=800 + r * 17)
            t0s.append(m1.eval_m1_point(m, task, 10, n=256, chunk=256)["bits"])
            t2s.append(m1.eval_m1_point(m, task, 3000, n=128, chunk=128)["bits"])
            t4s.append(m1.eval_m1_point(m, task, 250, n=256, noise=0.01, chunk=256)["bits"])
        row = dict(
            T0_02s_bits=round(float(np.mean(t0s)), 2),
            T2_60s_bits=round(float(np.mean(t2s)), 2),
            T4_noise_bits=round(float(np.mean(t4s)), 2),
        )
        out["results"][cname] = row
        print(f"  {cname:28s}: T0={row['T0_02s_bits']:5.2f}  T2(60s)={row['T2_60s_bits']:5.2f}  T4(10mV)={row['T4_noise_bits']:5.2f} / 32 bits", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"analog_m1_AChThetaDeltaCMOS_s{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _wrap_m3v2_plastic_nonideal(net, mem_noise=0.0, mem_bits=0, seed=777):
    """Wrap HybridMemoryCMOSLM._char_heard() to inject RRAM write noise & quantization into M_ctx, M_sp, E_K, E_Vc, E_Vch!"""
    if mem_noise <= 0.0 and mem_bits <= 0:
        return net
    orig_ch = net._char_heard
    dev = next(net.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)

    def _q_mem(T, lo, hi, bits):
        lv = (1 << bits) - 1
        return torch.round(((T.clamp(lo, hi) - lo) / (hi - lo)) * lv) / lv * (hi - lo) + lo

    def noisy_ch(st, ch, dt_log, S, dt, P):
        st_new = orig_ch(st, ch, dt_log, S, dt, P)
        for key in ("M_ctx", "M_sp", "E_K", "E_Vc", "E_Vch"):
            t0, t1 = st[key], st_new[key]
            delta = t1 - t0
            if mem_noise > 0.0 and float(delta.abs().max()) > 1e-7:
                eps = torch.empty_like(delta).normal_(0.0, mem_noise, generator=gen)
                t1 = t0 + delta * (1.0 + eps)
            if mem_bits > 0:
                if key == "E_Vch":
                    lo, hi = 0.0, 1.0  # strictly bounded unipolar [0, 1] memristors!
                elif key in ("E_K", "E_Vc"):
                    lo, hi = -1.0, 1.0
                elif key == "M_sp":
                    lo, hi = -2.0, 2.0
                else:
                    lo, hi = -4.0, 4.0
                t1 = _q_mem(t1, lo, hi, mem_bits)
            st_new[key] = t1
        return st_new

    net._char_heard = noisy_ch
    return net


@torch.no_grad()
def eval_m3v2_analog(seed, dev, rev="v2a"):
    import native_mem_lm_v2 as nm2
    import remember as rm
    import answer as an
    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    ck = nm2.ckpt_path("turns12", seed, rev=rev)
    assert ck.exists(), f"Missing M3 {rev} checkpoint {ck}"
    sv = torch.load(ck, map_location=dev, weights_only=False)
    net = nm2.build_net(vocab.size, seed, dev, width=sv.get("W", 236), rev=rev)
    net.load_state_dict(sv["model"])
    net.eval()
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    T_p = [q for q in tests if q["set"] == "new pairing"]
    T_s = [q for q in tests if q["set"] == "new subject"]

    conds = [
        ("clean", dict()),
        ("mismatch_5pct", dict(mismatch=0.05)),
        ("mismatch_10pct", dict(mismatch=0.10)),
        ("cap_spread_10pct", dict(cap_spread=0.10)),
        ("comp_offset_10mV", dict(comp_mv=10.0)),
        ("static_6bit", dict(q_bits=6)),
        ("combined_chip", dict(mismatch=0.05, cap_spread=0.10, comp_mv=10.0)),
        ("rram_write_noise_5pct", dict(mem_noise=0.05)),
        ("rram_write_noise_10pct", dict(mem_noise=0.10)),
        ("memristor_6bit_state", dict(mem_bits=6)),
        ("memristor_4bit_state", dict(mem_bits=4)),
        ("full_analog_memristor_chip", dict(mismatch=0.05, cap_spread=0.10, comp_mv=10.0, mem_noise=0.05, mem_bits=6)),
    ]
    tag = "m3v2" if rev == "v2a" else f"m3{rev}"
    out = dict(mode=tag, arm="HybridMemoryCMOSLM", rev=rev, seed=seed, results={})
    print(f"=== M4 Analog Silicon + RRAM Tolerance: M3 {rev} HybridMemoryCMOSLM s{seed} ===", flush=True)
    for cname, cfg in conds:
        m = _perturb_model(net, "m3v2", cfg, seed=601)
        m = _wrap_m3v2_plastic_nonideal(m, mem_noise=cfg.get("mem_noise", 0.0), mem_bits=cfg.get("mem_bits", 0), seed=950)
        mk = lambda B, mod=m: nm2.NativeStepperV2(mod, B, dev, an.ANSWER_TEMP)  # noqa: E731
        gen = torch.Generator(device=dev).manual_seed(9100 + seed)
        got_p = rm.generate(mk, vocab, [q["q"] for q in T_p], dev, gen)
        got_s = rm.generate(mk, vocab, [q["q"] for q in T_s], dev, gen)
        row = dict(
            M2_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_p, T_p)]),
            C1_pct=rm.real_words_pct(got_p),
            new_subj_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got_s, T_s)]),
        )
        out["results"][cname] = row
        print(f"  {cname:28s}: M2={row['M2_pct']:5.1f}%  C1={row['C1_pct']:5.1f}%  new_subj={row['new_subj_pct']:5.1f}%", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"analog_{tag}_HybridMemoryCMOSLM_s{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["m1", "m2", "m3", "m3v2"], required=True)
    ap.add_argument("--arm", default="DeltaCMOS")
    ap.add_argument("--rev", default="v2a")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default=None)
    o = ap.parse_args()
    dev = o.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if o.mode == "m1":
        eval_m1_analog(o.seed, dev)
    elif o.mode == "m2":
        eval_m2_analog(o.arm, o.scale, o.seed, dev)
    elif o.mode == "m3":
        eval_m3_analog(o.seed, dev)
    else:
        eval_m3v2_analog(o.seed, dev, rev=o.rev)


if __name__ == "__main__":
    main()
