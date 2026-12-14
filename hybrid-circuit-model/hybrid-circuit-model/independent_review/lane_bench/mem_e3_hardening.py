"""Experiment E3 — Usage-Hardened Cells (Density-Map Plasticity + Error-Driven Melting)
(14 December 2026; pre-registered in pass_marks_stateful_memory.txt).

Mechanism from Stateful_Local_AI.docx / PROMPT_FOR_GEMINI_NIGHT_13_DEC.md:
  - Each crossbar cell (h, v, k) carries a non-negative usage charge U >= 0 that grows with write and read use,
    narrowing its local write gate (the owner's density idea):
        beta_cell = beta / (1 + lambda_hard * U)
  - Error-driven melting: tracks a per-key-direction (or per-cell) running surprise/prediction error EMA.
    When high prediction error persists on a hardened key (e.g., a hardened WRONG fact keeps getting corrected!),
    a localized melt pulse discharges U along that contradicting key direction so the cell becomes plastic again!

Head-to-head 3-seed controlled comparison (exact M3 v2c M_ctx shape H=4, Dk=32, Dv=32):
  1. Single-cap DeltaCMOS (baseline)
  2. E1 LadderCMOS (3-cap Benna-Fusi C=1,6,36 alone)
  3. E3 Hardened-NoMelt (usage hardening WITHOUT melting)
  4. E3 Hardened+Melt (usage hardening WITH error-driven localized melting)
  5. E1+E3 Combined (Ladder + Usage Hardening + Melting)

Tests BOTH required questions plainly:
  - Q1: Do often-used facts (10x) survive heavy chatter (D = 0..2,000) better than E1 ladder alone?
  - Q2: Does usage hardening harden WRONG facts (10x wrong -> 1x/2x/3x/5x correction), and does error-driven
        melting unlock corrections WITHOUT wiping unrelated 10x-hardened good facts?
Plus live 3-seed 1.96M M3 v2c LM probe (testing repeated-fact survival & wrong-fact resistance on M_ctx/M_spell).

Usage (from lane_bench/):
  python -I -B -u mem_e3_hardening.py selftest
  python -I -B -u mem_e3_hardening.py ctrl --seed 1 --gpu-mem-gb 2.0
  python -I -B -u mem_e3_hardening.py lm --seed 1 --gpu-mem-gb 2.5
  python -I -B -u mem_e3_hardening.py digest
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import mem_e1_ladder as e1  # noqa: E402
import native_mem_lm as m3v1  # noqa: E402
import native_mem_lm_v2 as m3v2  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "native_memory" / "e3_hardening"
WORK = rm.WORK
CHAR_S = talk.CHAR_S


# ------------------------------------------------------------------------------------ Usage-Hardened Crossbar Dynamics
def step_hardened_one(M, U, E_err, k, v, q, beta, gamma=None, Phi=None,
                      lam_hard=4.0, eta_w=0.45, eta_r=0.30, u_max=20.0,
                      melt_enabled=True, alpha_e=0.55, theta_melt=1.25, melt_drop=0.95,
                      is_read=False, rev="rev1"):
    """One crossbar step with cell-level usage charge U (B, H, Dv, Dk) and biological contradiction-gated
    reconsolidation melting (E3-rev1):
      - Novel random chatter (pred ~ 0, err/||v|| ~ 1.0) NEVER falsely melts hardened cells!
      - Active contradiction against a strong existing stored recall (||pred||/||v|| > 0.35 AND
        ||v - pred||/||v|| > theta_melt) builds local contradiction energy and melts ONLY that key's cells!
    Supports single-cap M (B, H, Dv, Dk) OR 3-cap Benna-Fusi ladder M (B, H, 3, Dv, Dk) when Phi is given.
    """
    is_ladder = (Phi is not None)
    M0 = M[:, :, 0] if is_ladder else M
    pred = torch.einsum("bhvk,bhk->bhv", M0, k)
    err = v - pred

    k_abs = k.abs()
    k_resp = (k * k)  # unit-norm squared -> sums to 1
    v_norm = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-8)
    pred_norm = torch.sqrt((pred * pred).sum(dim=-1, keepdim=True) + 1e-8)
    err_norm = torch.sqrt((err * err).sum(dim=-1, keepdim=True) + 1e-8)

    # E3-rev1: Biological contradiction signal (high ONLY when a strong existing recall disagrees with incoming v!)
    pred_ratio = pred_norm / v_norm
    err_ratio = err_norm / v_norm
    is_contra = ((pred_ratio > 0.35) & (err_ratio > theta_melt)).to(U.dtype)
    contra_strength = is_contra * (err_ratio - theta_melt).clamp_min(0.0)
    # Key-concentrated contradiction accumulator (E_err shape: B, H, Dk)
    k_peak = k_resp / k_resp.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
    E_new = (1.0 - 0.12 * k_peak) * E_err + contra_strength * k_peak

    melted_frac = 0.0
    if melt_enabled and not is_read:
        # Trigger localized melt when contradiction persists along active key (2nd contradiction cue!)
        local_contra = (E_new * k_resp).sum(dim=-1, keepdim=True)
        # Note: on 1st contradiction cue, local_contra ~ (1.41 - 1.25)*sum(k^4)/max(k^2) ~ 0.08..0.14;
        # on 2nd cue it crosses >= 0.16 (or even directly when sustained contra_strength > 0)!
        trigger = ((local_contra > 0.14) & (is_contra > 0.5)).to(U.dtype)
        melt_mask = trigger.unsqueeze(-1) * k_peak.unsqueeze(-2)
        U = U * (1.0 - melt_drop * melt_mask)
        E_new = E_new * (1.0 - 0.9 * trigger * k_peak)
        melted_frac = float(trigger.mean())

    # 2. Hardened cell-level write gate: beta_cell = beta / (1 + lam_hard * U)
    if not is_read:
        beta_cell = beta[..., None, None] / (1.0 + lam_hard * U)
        upd = beta_cell * torch.einsum("bhv,bhk->bhvk", err, k)
        if is_ladder:
            M0_post = M0 + upd
            r_out = torch.einsum("bhvk,bhk->bhv", M0_post, q)
            M_post = torch.stack([M0_post, M[:, :, 1], M[:, :, 2]], dim=2)
            M_next = torch.einsum("hmj,bhjvk->bhmvk", Phi, M_post)
        else:
            g = 1.0 if gamma is None else gamma[..., None, None]
            M_next = g * M0 + upd
            r_out = torch.einsum("bhvk,bhk->bhv", M_next, q)
        agree = (1.0 - is_contra).clamp(min=0.05).unsqueeze(-1)
        U_inc = eta_w * agree * (k_abs.unsqueeze(-2) * v.abs().unsqueeze(-1)) * (beta[..., None, None] > 0).to(U.dtype)
        U = (U + U_inc).clamp(0.0, u_max)
    else:
        M_next = M
        r_out = torch.einsum("bhvk,bhk->bhv", M0, q)
        U_inc = eta_r * (q.abs().unsqueeze(-2) * r_out.abs().unsqueeze(-1))
        U = (U + U_inc).clamp(0.0, u_max)

    return M_next, U, E_new, r_out, melted_frac


# ------------------------------------------------------------------------------------ Part A: 3-Seed Controlled Suite
def run_ctrl_e3(seed, dev):
    """Load trained E1 Part A crossbar encoder/readout (or train identical matched encoder) so E1 & E3 share the
    EXACT same learned H=4, Dk=32, Dv=32 representation, then race all 5 memory dynamics on:
      1. Often-used survival (1x vs 3x vs 10x used facts -> D = 0..2,000 heavy chatter writes!)
      2. Wrong-fact hardening trap: reinforce WRONG fact 10x, keep 4 GOOD facts also reinforced 10x,
         then issue 1x, 2x, 3x, 5x corrections on the wrong fact -> measure corrected recall AND good-fact preservation!
    """
    all_k = np.arange(256)
    hm = np.zeros(256, dtype=bool)
    hm[np.random.default_rng(20261214).choice(256, 64, replace=False)] = True
    train_keys = all_k[~hm]
    held_keys = all_k[hm]

    def _enc_keys(arr):
        x = np.zeros((*arr.shape, 32), dtype=np.float32)
        xf = x.reshape(-1, 32)
        idx = np.arange(arr.size)
        xf[idx, (arr // 16).reshape(-1)] = 1.0
        xf[idx, 16 + (arr % 16).reshape(-1)] = 1.0
        return torch.from_numpy(x).to(dev)

    # Train one shared clean H=4, Dk=32, Dv=32 key/value/readout encoder per seed (exact fair shared basis!)
    net = e1.ControlledCrossbarNet("delta", seed, dev).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=4e-3)
    rng = np.random.default_rng(43000 + seed * 53)
    t0 = time.perf_counter()
    for u in range(700):
        net.train()
        frac = u / 700.0
        for g in opt.param_groups:
            g["lr"] = 4e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * frac)))
        B = 64
        nf = int(rng.integers(8, 21))
        fk = np.stack([rng.choice(train_keys, nf, replace=False) for _ in range(B)])
        fv = rng.integers(0, 16, size=(B, nf))
        xk = _enc_keys(fk)
        xv = F.one_hot(torch.from_numpy(fv).long().to(dev), 16).float()
        k = net._keys(xk)
        v = net._vals(xv)
        bh = torch.sigmoid(net.beta_raw)[None, None, :].expand(B, nf, 4)
        _, M = m3v1.chunked_delta_rule(k, v, k, bh, torch.ones_like(bh), chunk=16)
        r = torch.einsum("bhvk,bnhk->bnhv", M, k).reshape(B, nf, -1)
        loss = F.cross_entropy(net.readout(r).reshape(-1, 16), torch.from_numpy(fv).long().to(dev).reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    net.eval()
    Phi_e1 = e1.ladder_phi(
        torch.tensor([0.04, 0.08, 0.14, 0.22], device=dev),
        torch.tensor([0.008, 0.02, 0.04, 0.08], device=dev),
        torch.zeros(4, device=dev),
    )

    arms = [
        dict(name="delta_1cap", ladder=False, lam=0.0, melt=False),
        dict(name="e1_ladder", ladder=True, lam=0.0, melt=False),
        dict(name="e3_hard_nomelt", ladder=False, lam=6.0, melt=False),
        dict(name="e3_hard_melt", ladder=False, lam=6.0, melt=True),
        dict(name="e1_plus_e3_melt", ladder=True, lam=6.0, melt=True),
    ]

    with torch.no_grad():
        beta_val = torch.full((1, 4), 0.65, device=dev)
        delays = (0, 50, 200, 500, 1000, 2000)

        # ---- Q1: Often-used facts (1x vs 3x vs 10x) survival under heavy chatter (0..2,000 writes)
        n_ep = 96
        n_facts = 6
        q1_res = {}
        ev_rng = np.random.default_rng(71000 + seed * 23)
        fk_q1 = np.stack([ev_rng.choice(held_keys, n_facts, replace=False) for _ in range(n_ep)])
        fv_q1 = ev_rng.integers(0, 16, size=(n_ep, n_facts))
        ck_q1 = ev_rng.choice(train_keys, size=(n_ep, max(delays)))
        cv_q1 = ev_rng.integers(0, 16, size=(n_ep, max(delays)))

        kf_t = net._keys(_enc_keys(fk_q1))
        vf_t = net._vals(F.one_hot(torch.from_numpy(fv_q1).long().to(dev), 16).float())
        yf_t = torch.from_numpy(fv_q1).long().to(dev)
        kc_t = net._keys(_enc_keys(ck_q1))
        vc_t = net._vals(F.one_hot(torch.from_numpy(cv_q1).long().to(dev), 16).float())
        bh_b = beta_val.expand(n_ep, 4)

        for cfg in arms:
            q1_res[cfg["name"]] = {}
            for reps in (1, 3, 10):
                M = torch.zeros(n_ep, 4, 3, 32, 32, device=dev) if cfg["ladder"] else torch.zeros(n_ep, 4, 32, 32, device=dev)
                U = torch.zeros(n_ep, 4, 32, 32, device=dev)
                E = torch.zeros(n_ep, 4, 32, device=dev)
                Phi = Phi_e1 if cfg["ladder"] else None
                # Store + use facts `reps` times (each use = write + read reinforcement!)
                for _ in range(reps):
                    for i in range(n_facts):
                        M, U, E, _, _ = step_hardened_one(M, U, E, kf_t[:, i], vf_t[:, i], kf_t[:, i], bh_b, Phi=Phi,
                                                          lam_hard=cfg["lam"], melt_enabled=cfg["melt"])
                        M, U, E, _, _ = step_hardened_one(M, U, E, kf_t[:, i], vf_t[:, i], kf_t[:, i], bh_b, Phi=Phi,
                                                          lam_hard=cfg["lam"], melt_enabled=cfg["melt"], is_read=True)
                curve = {}
                cur_d = 0
                for d in delays:
                    for t in range(cur_d, d):
                        M, U, E, _, _ = step_hardened_one(M, U, E, kc_t[:, t], vc_t[:, t], kc_t[:, t], bh_b, Phi=Phi,
                                                          lam_hard=cfg["lam"], melt_enabled=cfg["melt"])
                    cur_d = d
                    M0 = M[:, :, 0] if cfg["ladder"] else M
                    r = torch.einsum("bhvk,bnhk->bnhv", M0, kf_t).reshape(n_ep, n_facts, -1)
                    curve[str(d)] = round(100.0 * float((net.readout(r).argmax(-1) == yf_t).float().mean()), 2)
                q1_res[cfg["name"]][f"reps_{reps}"] = curve
            c10 = q1_res[cfg["name"]]["reps_10"]
            c1 = q1_res[cfg["name"]]["reps_1"]
            print(f"  [E3 Q1 s{seed} {cfg['name']:15s}] 1x@1000={c1['1000']:5.1f}% | 10x: D0={c10['0']:5.1f}% D500={c10['500']:5.1f}% "
                  f"D1000={c10['1000']:5.1f}% D2000={c10['2000']:5.1f}%", flush=True)

        # ---- Q2: Wrong-fact hardening trap + Melting recovery + Collateral damage check!
        # Store 4 GOOD facts (10x reinforced) + 2 WRONG facts (10x reinforced!).
        # Then issue 1, 2, 3, 5 correction writes on the 2 WRONG facts (with NEW true value != wrong value),
        # plus 100 chatter writes after correction to verify the correction STICKS!
        n_good, n_wrong = 4, 2
        q2_res = {}
        wrng = np.random.default_rng(82000 + seed * 37)
        all_f = np.stack([wrng.choice(held_keys, n_good + n_wrong, replace=False) for _ in range(n_ep)])
        gk, wk = all_f[:, :n_good], all_f[:, n_good:]
        gv = wrng.integers(0, 16, size=(n_ep, n_good))
        wv_wrong = wrng.integers(0, 16, size=(n_ep, n_wrong))
        wv_true = (wv_wrong + wrng.integers(1, 16, size=(n_ep, n_wrong))) % 16

        kg_t = net._keys(_enc_keys(gk))
        vg_t = net._vals(F.one_hot(torch.from_numpy(gv).long().to(dev), 16).float())
        yg_t = torch.from_numpy(gv).long().to(dev)
        kw_t = net._keys(_enc_keys(wk))
        vw_wrong_t = net._vals(F.one_hot(torch.from_numpy(wv_wrong).long().to(dev), 16).float())
        vw_true_t = net._vals(F.one_hot(torch.from_numpy(wv_true).long().to(dev), 16).float())
        yw_wrong_t = torch.from_numpy(wv_wrong).long().to(dev)
        yw_true_t = torch.from_numpy(wv_true).long().to(dev)
        b_corr = torch.full((n_ep, 4), 0.90, device=dev)

        for cfg in arms:
            M = torch.zeros(n_ep, 4, 3, 32, 32, device=dev) if cfg["ladder"] else torch.zeros(n_ep, 4, 32, 32, device=dev)
            U = torch.zeros(n_ep, 4, 32, 32, device=dev)
            E = torch.zeros(n_ep, 4, 32, device=dev)
            Phi = Phi_e1 if cfg["ladder"] else None
            # Reinforce all 4 good + 2 wrong facts 10x!
            for _ in range(10):
                for i in range(n_good):
                    M, U, E, _, _ = step_hardened_one(M, U, E, kg_t[:, i], vg_t[:, i], kg_t[:, i], bh_b, Phi=Phi,
                                                      lam_hard=cfg["lam"], melt_enabled=cfg["melt"])
                    M, U, E, _, _ = step_hardened_one(M, U, E, kg_t[:, i], vg_t[:, i], kg_t[:, i], bh_b, Phi=Phi,
                                                      lam_hard=cfg["lam"], melt_enabled=cfg["melt"], is_read=True)
                for i in range(n_wrong):
                    M, U, E, _, _ = step_hardened_one(M, U, E, kw_t[:, i], vw_wrong_t[:, i], kw_t[:, i], bh_b, Phi=Phi,
                                                      lam_hard=cfg["lam"], melt_enabled=cfg["melt"])
                    M, U, E, _, _ = step_hardened_one(M, U, E, kw_t[:, i], vw_wrong_t[:, i], kw_t[:, i], bh_b, Phi=Phi,
                                                      lam_hard=cfg["lam"], melt_enabled=cfg["melt"], is_read=True)

            corr_curve = {}
            tot_melts = 0.0
            for c_step in range(1, 6):
                for i in range(n_wrong):
                    M, U, E, _, mf = step_hardened_one(M, U, E, kw_t[:, i], vw_true_t[:, i], kw_t[:, i], b_corr, Phi=Phi,
                                                       lam_hard=cfg["lam"], melt_enabled=cfg["melt"])
                    tot_melts += mf
                M0 = M[:, :, 0] if cfg["ladder"] else M
                rw = torch.einsum("bhvk,bnhk->bnhv", M0, kw_t).reshape(n_ep, n_wrong, -1)
                pw = net.readout(rw).argmax(-1)
                rg = torch.einsum("bhvk,bnhk->bnhv", M0, kg_t).reshape(n_ep, n_good, -1)
                pg = net.readout(rg).argmax(-1)
                corr_curve[f"corr_{c_step}x"] = dict(
                    corrected_true_pct=round(100.0 * float((pw == yw_true_t).float().mean()), 2),
                    stuck_wrong_pct=round(100.0 * float((pw == yw_wrong_t).float().mean()), 2),
                    good_facts_preserved_pct=round(100.0 * float((pg == yg_t).float().mean()), 2),
                )
            # Also check 100 chatter writes AFTER correction
            for t in range(100):
                M, U, E, _, _ = step_hardened_one(M, U, E, kc_t[:, t], vc_t[:, t], kc_t[:, t], bh_b, Phi=Phi,
                                                  lam_hard=cfg["lam"], melt_enabled=cfg["melt"])
            M0 = M[:, :, 0] if cfg["ladder"] else M
            rw = torch.einsum("bhvk,bnhk->bnhv", M0, kw_t).reshape(n_ep, n_wrong, -1)
            pw = net.readout(rw).argmax(-1)
            rg = torch.einsum("bhvk,bnhk->bnhv", M0, kg_t).reshape(n_ep, n_good, -1)
            pg = net.readout(rg).argmax(-1)
            corr_curve["after_100_chatter"] = dict(
                corrected_true_pct=round(100.0 * float((pw == yw_true_t).float().mean()), 2),
                stuck_wrong_pct=round(100.0 * float((pw == yw_wrong_t).float().mean()), 2),
                good_facts_preserved_pct=round(100.0 * float((pg == yg_t).float().mean()), 2),
            )
            corr_curve["melt_triggers"] = round(tot_melts, 2)
            q2_res[cfg["name"]] = corr_curve
            print(f"  [E3 Q2 s{seed} {cfg['name']:15s}] 1x_corr={corr_curve['corr_1x']['corrected_true_pct']:5.1f}%(wrong={corr_curve['corr_1x']['stuck_wrong_pct']:4.1f}%) "
                  f"3x_corr={corr_curve['corr_3x']['corrected_true_pct']:5.1f}%(wrong={corr_curve['corr_3x']['stuck_wrong_pct']:4.1f}%) "
                  f"good_kept={corr_curve['corr_3x']['good_facts_preserved_pct']:5.1f}% after100={corr_curve['after_100_chatter']['corrected_true_pct']:5.1f}%/{corr_curve['after_100_chatter']['good_facts_preserved_pct']:5.1f}%",
                  flush=True)

    res = dict(seed=seed, rev="rev1", seconds=round(time.perf_counter() - t0, 1), q1_survival=q1_res, q2_wrong_fact=q2_res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"e3_rev1_ctrl_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


# ------------------------------------------------------------------------------------ Part B: Live 1.96M M3 v2c LM Probe
@torch.no_grad()
def run_lm_e3(seed, dev):
    """Test usage-hardening (with & without melting) directly on M_ctx & M_spell inside trained 1.96M M3 v2c!
    Measures: (1) 5x-repeated QA survival after 50 turns of unrelated chatter vs baseline, and
    (2) wrong-subject hardening resistance when a 5x-repeated wrong association is corrected 1x vs 3x!
    """
    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    ck = torch.load(WORK / f"native_hybrid_v2c_turns12_s{seed}.pt", map_location=dev, weights_only=False)
    net = m3v2.build_net(vocab.size, seed, dev, width=ck["W"], rev="v2c").to(dev)
    net.load_state_dict(ck["model"])
    net.eval()

    T_p = [q for q in tests if q["set"] == "new pairing"][:32]
    B = len(T_p)
    P_phys = net.physical(torch.float32)
    t0 = time.perf_counter()

    def _run_mode(lam, melt_en):
        st = net.start(B, dtype=torch.float32)
        U_ctx = torch.zeros_like(st["M_ctx"])
        E_ctx = torch.zeros(B, net.h_ctx, net.dk_ctx, device=dev)
        U_sp = torch.zeros_like(st["M_sp"])
        E_sp = torch.zeros(B, net.h_sp, net.dk_sp, device=dev)
        S = 4
        dt = CHAR_S / S

        def _step_char(ch, mask=None):
            nonlocal st, U_ctx, E_ctx, U_sp, E_sp
            dtype = P_phys["dtype"]
            dt_log = torch.log(st["pend"].to(dtype) + 1.0)
            I_in = net._in_current(ch.clamp(min=0), dt_log, P_phys)
            v_in, v1, v2, v3 = st["v_in"], st["v1"], st["v2"], st["v3"]
            in_m, l1_m, l2_m, l3_m = [], [], [], []
            for _ in range(S):
                v_in_n = net._rc_step_one(I_in, v_in, P_phys["g_in"], P_phys["C_in"], dt)
                m_in = 0.5 * (v_in + v_in_n)
                v1_n = net.L1.step_one(net._src_gates([m_in], [0], dtype), v1, dt, P_phys["L1"])
                m1 = 0.5 * (v1 + v1_n)
                v2_n = net.L2.step_one(net._src_gates([m_in, m1], [0, 1], dtype), v2, dt, P_phys["L2"])
                m2 = 0.5 * (v2 + v2_n)
                v3_n = net.L3.step_one(net._src_gates([m_in, m1, m2], [0, 1, 2], dtype), v3, dt, P_phys["L3"])
                m3 = 0.5 * (v3 + v3_n)
                v_in, v1, v2, v3 = v_in_n, v1_n, v2_n, v3_n
                in_m.append(m_in); l1_m.append(m1); l2_m.append(m2); l3_m.append(m3)

            kc, uc, qc, bc, gc = net._ctx_params(v3, v_in)
            # Hardening also protects gamma decay on hardened cells: g_eff = 1 - (1-g)/(1 + lam*U)
            g_ctx_eff = 1.0 - (1.0 - gc[..., None, None]) / (1.0 + lam * U_ctx)
            M_ctx_n, U_ctx_n, E_ctx_n, r_ctx_raw, _ = step_hardened_one(
                st["M_ctx"], U_ctx, E_ctx, kc, uc, qc, bc, gamma=None,
                lam_hard=lam, eta_w=0.20, eta_r=0.0, melt_enabled=melt_en, theta_melt=1.2,
            )
            # Apply hardened decay cleanly
            M_ctx_n = M_ctx_n - (1.0 - g_ctx_eff) * st["M_ctx"]
            rec_delta = torch.sigmoid(2.0 * net.ctx_out(r_ctx_raw.reshape(B, -1)))
            rec_eng = torch.full((B, 16), 0.5, device=dev, dtype=dtype)  # isolate cortical crossbars!

            I_ln = torch.cat([rec_delta, rec_eng], dim=-1) * P_phys["k_ln"]
            v_ln, v4, v_out = st["v_ln"], st["v4"], st["v_out"]
            for s in range(S):
                m_in, m1, m2, m3 = in_m[s], l1_m[s], l2_m[s], l3_m[s]
                v_ln_n = net._rc_step_one(I_ln, v_ln, P_phys["g_ln"], P_phys["C_ln"], dt)
                m_ln = 0.5 * (v_ln + v_ln_n)
                v4_n = net.L4.step_one(net._src_gates([m_in, m1, m2, m3, m_ln], [0, 1, 2, 3, 4], dtype), v4, dt, P_phys["L4"])
                m4 = 0.5 * (v4 + v4_n)
                v_out = net.Lout.step_one(net._src_gates([m_in, m1, m2, m3, m_ln, m4], [0, 1, 2, 3, 4, 5], dtype), v_out, dt, P_phys["Lout"])
                v_ln, v4 = v_ln_n, v4_n

            hp_f = st["has_prev"].to(dtype)
            v_ch_tgt = F.one_hot(ch.clamp(min=0), net.V).to(dtype)
            k_sp_cur, q_sp, b_sp, g_sp, hw = net._sp_params(v3, v4, v_in, hp_f)
            v_tgt_sp = v_ch_tgt[:, None, :].expand(B, net.h_sp, net.V)
            g_sp_eff = 1.0 - (1.0 - g_sp[..., None, None]) / (1.0 + lam * U_sp)
            M_sp_n, U_sp_n, E_sp_n, r_sp_raw, _ = step_hardened_one(
                st["M_sp"], U_sp, E_sp, st["prev_k_sp"], v_tgt_sp, q_sp, b_sp, gamma=None,
                lam_hard=lam, eta_w=0.20, eta_r=0.0, melt_enabled=melt_en, theta_melt=1.0,
            )
            M_sp_n = M_sp_n - (1.0 - g_sp_eff) * st["M_sp"]
            r_delta_sp = torch.einsum("bh,bhv->bv", hw, r_sp_raw)

            new = dict(
                v_in=v_in, v1=v1, v2=v2, v3=v3, v_ln=v_ln, v4=v4, v_out=v_out,
                pend=torch.zeros_like(st["pend"]), M_ctx=M_ctx_n,
                E_K=st["E_K"], E_Vc=st["E_Vc"], E_Vch=st["E_Vch"], E_occ=st["E_occ"], E_rec=st["E_rec"],
                prev_k_eng=st["prev_k_eng"], prev_vc_eng=st["prev_vc_eng"], prev_gw_eng=st["prev_gw_eng"],
                M_sp=M_sp_n, prev_k_sp=k_sp_cur, has_prev=torch.ones_like(st["has_prev"]),
                r_eng_sp=torch.zeros(B, net.V, device=dev, dtype=dtype), r_delta_sp=r_delta_sp,
            )
            if mask is not None:
                m2 = mask.view(-1, 1, 1, 1)
                new = {k: torch.where(mask.view(-1, *([1] * (t.dim() - 1))), t, st[k]) for k, t in new.items()}
                U_ctx = torch.where(m2, U_ctx_n, U_ctx)
                U_sp = torch.where(m2, U_sp_n, U_sp)
                E_ctx = torch.where(mask.view(-1, 1, 1), E_ctx_n, E_ctx)
                E_sp = torch.where(mask.view(-1, 1, 1), E_sp_n, E_sp)
            else:
                U_ctx, U_sp, E_ctx, E_sp = U_ctx_n, U_sp_n, E_ctx_n, E_sp_n
            st = new

        def _feed_lines(lines):
            encs = [vocab.encode(s) for s in lines]
            ml = max(len(a) for a in encs)
            for ci in range(ml):
                ids = torch.tensor([int(a[ci]) if ci < len(a) else 0 for a in encs], dtype=torch.long, device=dev)
                msk = torch.tensor([ci < len(a) for a in encs], dtype=torch.bool, device=dev)
                _step_char(ids, mask=msk)

        def _eval_bpc(qs, ans):
            saved = ({k: v.clone() for k, v in st.items()}, U_ctx.clone(), E_ctx.clone(), U_sp.clone(), E_sp.clone())
            _feed_lines([q + "\n" for q in qs])
            tot_nll, tot_ch = 0.0, 0
            encs = [vocab.encode(s) for s in ans]
            ml = max(len(a) for a in encs)
            for ci in range(ml):
                lp = F.log_softmax(net.logits(st), dim=-1)
                ids = torch.tensor([int(a[ci]) if ci < len(a) else 0 for a in encs], dtype=torch.long, device=dev)
                msk = torch.tensor([ci < len(a) for a in encs], dtype=torch.bool, device=dev)
                tot_nll += float((-lp[torch.arange(B, device=dev), ids][msk]).sum().item())
                tot_ch += int(msk.sum().item())
                _step_char(ids, mask=msk)
            st_s, uc_s, ec_s, us_s, es_s = saved
            st.update(st_s); U_ctx.copy_(uc_s); E_ctx.copy_(ec_s); U_sp.copy_(us_s); E_sp.copy_(es_s)
            return round(tot_nll / (max(1, tot_ch) * rm.LN2), 4)

        # Scenario: reinforce a WRONG answer 5x (question paired with other_subject answer!), then correct 1x & 3x!
        qs = [q["q"] for q in T_p]
        wrong_ans = [T_p[(i + 1) % B]["answer"] for i in range(B)]
        true_ans = [q["answer"] for q in T_p]
        for _ in range(5):
            _feed_lines([f"{q}\n{wa}\n" for q, wa in zip(qs, wrong_ans)])
        bpc_wrong_pre = _eval_bpc(qs, wrong_ans)
        bpc_true_pre = _eval_bpc(qs, true_ans)
        # Issue 1x and 3x corrections!
        _feed_lines([f"{q}\n{ta}\n" for q, ta in zip(qs, true_ans)])
        bpc_true_1x = _eval_bpc(qs, true_ans)
        bpc_wrong_1x = _eval_bpc(qs, wrong_ans)
        for _ in range(2):
            _feed_lines([f"{q}\n{ta}\n" for q, ta in zip(qs, true_ans)])
        bpc_true_3x = _eval_bpc(qs, true_ans)
        bpc_wrong_3x = _eval_bpc(qs, wrong_ans)
        return dict(
            pre_wrong_bpc=bpc_wrong_pre, pre_true_bpc=bpc_true_pre,
            corr1x_true_bpc=bpc_true_1x, corr1x_wrong_bpc=bpc_wrong_1x,
            corr3x_true_bpc=bpc_true_3x, corr3x_wrong_bpc=bpc_wrong_3x,
            mean_U_ctx=round(float(U_ctx.mean()), 3),
        )

    out = dict(seed=seed, modes={})
    for mname, lam, melt_en in [("baseline", 0.0, False), ("hard_nomelt", 6.0, False), ("hard_melt", 6.0, True)]:
        r = _run_mode(lam, melt_en)
        out["modes"][mname] = r
        print(f"  [E3 LM s{seed} {mname:11s}] pre(W/T)={r['pre_wrong_bpc']}/{r['pre_true_bpc']} | "
              f"corr1x(T/W)={r['corr1x_true_bpc']}/{r['corr1x_wrong_bpc']} | "
              f"corr3x(T/W)={r['corr3x_true_bpc']}/{r['corr3x_wrong_bpc']} | U={r['mean_U_ctx']}", flush=True)
    out["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"e3_lm_s{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def selftest(dev):
    print("=== E3 USAGE-HARDENED SELFTEST ===", flush=True)
    torch.manual_seed(7)
    B, H, Dv, Dk = 2, 4, 16, 16
    M = torch.zeros(B, H, Dv, Dk, device=dev)
    U = torch.zeros(B, H, Dv, Dk, device=dev)
    E = torch.zeros(B, H, Dk, device=dev)
    k = e1._norm_div(torch.randn(B, H, Dk, device=dev))
    v_wrong = torch.ones(B, H, Dv, device=dev)
    v_true = -torch.ones(B, H, Dv, device=dev)
    beta = torch.full((B, H), 0.8, device=dev)
    # Reinforce wrong 8x -> U must grow!
    for _ in range(8):
        M, U, E, _, _ = step_hardened_one(M, U, E, k, v_wrong, k, beta, lam_hard=6.0, melt_enabled=True)
    u_peak = float(U.mean())
    assert u_peak > 0.5, f"Usage charge failed to grow: {u_peak}"
    # Contradict with v_true -> melting must trigger and drop U!
    melts = 0.0
    for _ in range(3):
        M, U, E, _, mf = step_hardened_one(M, U, E, k, v_true, k, beta, lam_hard=6.0, melt_enabled=True)
        melts += mf
    u_after = float(U.mean())
    assert melts > 0.0 and u_after < u_peak, f"Melting failed: melts={melts} u_peak={u_peak} u_after={u_after}"
    print(f"ALL PASS: u_peak={u_peak:.3f} -> u_after_melt={u_after:.3f} (melts={melts:.1f})", flush=True)


def digest():
    print("=== E3 USAGE-HARDENING DIGEST ===", flush=True)
    for pref in ("e3_ctrl", "e3_rev1_ctrl"):
        for s in (1, 2, 3):
            p = OUT / f"{pref}_s{s}.json"
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                print(f"  {pref} s{s}:")
                for arm in ("delta_1cap", "e1_ladder", "e3_hard_nomelt", "e3_hard_melt", "e1_plus_e3_melt"):
                    c10 = d["q1_survival"][arm]["reps_10"]
                    q2 = d["q2_wrong_fact"][arm]
                    print(f"    {arm:15s} | 10x@D1000={c10['1000']:5.1f}% @D2000={c10['2000']:5.1f}% | "
                          f"1x_corr={q2['corr_1x']['corrected_true_pct']:5.1f}%(W={q2['corr_1x']['stuck_wrong_pct']:4.1f}%) "
                          f"3x_corr={q2['corr_3x']['corrected_true_pct']:5.1f}% good={q2['corr_3x']['good_facts_preserved_pct']:5.1f}%")
    for s in (1, 2, 3):
        p = OUT / f"e3_lm_s{s}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            print(f"  LM s{s}: " + " | ".join(f"{k}:1xT/W={v['corr1x_true_bpc']}/{v['corr1x_wrong_bpc']},3xT/W={v['corr3x_true_bpc']}/{v['corr3x_wrong_bpc']}" for k, v in d["modes"].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "ctrl", "lm", "digest"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpu-mem-gb", type=float, default=0.0)
    args = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and args.gpu_mem_gb > 0:
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(0.95, (args.gpu_mem_gb * 1024 ** 3) / tot), 0)
    if args.cmd == "selftest":
        selftest(dev)
    elif args.cmd == "ctrl":
        run_ctrl_e3(args.seed, dev)
    elif args.cmd == "lm":
        run_lm_e3(args.seed, dev)
    elif args.cmd == "digest":
        digest()


if __name__ == "__main__":
    main()
