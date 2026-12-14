"""Experiment E2 — Protected Corrections via Soft Null-Space Projection (Sherman-Morrison)
(14 December 2026; pre-registered in pass_marks_stateful_memory.txt).

Exact mechanism from Stateful_Local_AI.docx / PROMPT_FOR_GEMINI_NIGHT_13_DEC.md:
  - Protected corrections maintain per-head soft null-space projector P = a (a I + C)^{-1} where
    C = sum_i q_i q_i^T is built from the protected facts' READ QUERIES q (NOT write keys k!).
  - Updated incrementally in O(Dk^2) via exact Sherman-Morrison (ZERO matrix inversion):
        P <- P - (P q)(P q)^T / (a + q^T P q)
  - Every subsequent non-protected write replaces write key k with k_proj = P k.
  - Because (P k)^T q_prot = k^T (P q_prot) = O(a) -> 0, subsequent chatter writes cannot corrupt
    protected readouts M @ q_prot even when write keys k_prot != read queries q_prot!

Contains:
  1. Part A (`ctrl`): 3-seed controlled asymmetric crossbar (H=4, Dk=32, Dv=32 — exact M3 v2c M_ctx shape,
     distinct statement write-key k vs question read-query q!):
       - Heavy chatter survival (D = 0..2,000 unrelated writes): unprotected (P=I) vs E2 read-query (C=sum q q^T)
         vs write-key ablation (C=sum k k^T) across ridge a in {0.005, 0.01, 0.05, 0.2}.
       - Exact capacity / room-exhaustion sweep: N_prot in {0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64},
         measuring protected recall, fresh unprotected new-fact learning, and remaining rank trace(P)/Dk!
  2. Part B (`lm`): Live 3-seed 1.96M M3 v2c LM evaluation (native_hybrid_v2c_turns12_s{1,2,3}.pt, ZERO retraining!):
       - Protects real English QA corrections in M_ctx & M_spell via exact Layer-3/4 read queries q, then streams
         heavy unrelated chatter (0..200 turns / ~6,000 chars): compares unprotected vs E2-pure (k->Pk) vs
         E2-shield (k->Pk + subspace decay protection) vs write-key ablation (C=sum k k^T), across both
         crossbars-isolated and full HybridMemoryCMOSLM readout!
       - Sweeps N_prot in {0, 1, 2, 4, 8, 16, 24, 32, 48} protected turns to find exact live-LM room limit!

Usage (from lane_bench/):
  python -I -B -u mem_e2_nullspace.py selftest
  python -I -B -u mem_e2_nullspace.py ctrl --seed 1 --gpu-mem-gb 2.0
  python -I -B -u mem_e2_nullspace.py lm --seed 1 --gpu-mem-gb 2.5
  python -I -B -u mem_e2_nullspace.py digest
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
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as an  # noqa: E402
import native_mem_lm as m3v1  # noqa: E402
import native_mem_lm_v2 as m3v2  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

OUT = HERE / "results" / "native_memory" / "e2_nullspace"
WORK = rm.WORK
CHAR_S = talk.CHAR_S


def _norm_div(x, eps=1e-5):
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


# ------------------------------------------------------------------------------------ Exact Sherman-Morrison Projector
def init_projector(B, H, Dk, dev, dtype=torch.float32):
    return torch.eye(Dk, device=dev, dtype=dtype).view(1, 1, Dk, Dk).expand(B, H, Dk, Dk).clone()


def sherman_morrison_update(P, q, a=0.01):
    """Exact rank-1 Sherman-Morrison maintenance of P = a (a I + C)^{-1}, C <- C + q q^T:
       P <- P - (P q)(P q)^T / (a + q^T P q)
    P: (B, H, Dk, Dk), q: (B, H, Dk)
    """
    Pq = torch.einsum("bhij,bhj->bhi", P, q)                                  # (B, H, Dk)
    denom = float(a) + (q * Pq).sum(dim=-1, keepdim=True).clamp_min(1e-12)    # (B, H, 1)
    return P - torch.einsum("bhi,bhj->bhij", Pq, Pq) / denom.unsqueeze(-1)


def step_delta_nullspace(M, k, v, q, beta, gamma, P=None, shield_decay=False):
    """Delta-rule step with soft null-space projected write key k_proj = P k.
    If shield_decay=False (literal k -> P k):
       M_new = gamma * M + beta * (v - gamma * M k) (P k)^T
    If shield_decay=True (also shields protected read-query subspace from uniform gamma decay):
       M_new = M - (1 - gamma) * (M @ P) + beta * (v - (M - (1 - gamma) * (M @ P)) k) (P k)^T
    """
    if P is None:
        return m3v1.step_delta_one(M, k, v, q, beta, gamma)
    k_proj = torch.einsum("bhij,bhj->bhi", P, k)
    if shield_decay:
        M_dec = M - (1.0 - gamma)[..., None, None] * torch.einsum("bhvj,bhjk->bhvk", M, P)
    else:
        M_dec = gamma[..., None, None] * M
    pred = torch.einsum("bhvk,bhk->bhv", M_dec, k)
    err = v - pred
    M_new = M_dec + beta[..., None, None] * torch.einsum("bhv,bhk->bhvk", err, k_proj)
    r_out = torch.einsum("bhvk,bhk->bhv", M_new, q)
    return M_new, r_out


# ------------------------------------------------------------------------------------ Part A: Asymmetric Crossbar (k != q)
class AsymmetricCrossbarNet(nn.Module):
    """Exact M3 v2c M_ctx shape (H=4, Dk=32, Dv=32) with realistic asymmetric statement-write key k vs
    question-read query q (mirroring ctx_k(v3) vs ctx_q(v3, v_in) in HybridMemoryCMOSLM!).
    Specifically, each compositional fact key x has a statement encoding k(x) and a distinct question query
    encoding q(x) = norm(cos(theta)*k(x) + sin(theta)*u_q(x)) with orthogonal question-syntax shift u_q(x)!
    """

    def __init__(self, seed, dev, H=4, Dk=32, Dv=32, n_val=16, q_shift_sin=0.65):
        super().__init__()
        self.H, self.Dk, self.Dv, self.n_val = H, Dk, Dv, n_val
        self.q_sin = q_shift_sin
        self.q_cos = math.sqrt(max(0.0, 1.0 - q_shift_sin ** 2))
        torch.manual_seed(seed)
        self.key_enc = nn.Sequential(nn.Linear(32, 128, device=dev), nn.SiLU(), nn.Linear(128, H * Dk, device=dev))
        # Independent orthogonal question-context shift (distinct from write key!)
        self.q_shift = nn.Sequential(nn.Linear(32, 128, device=dev), nn.SiLU(), nn.Linear(128, H * Dk, device=dev))
        self.val_enc = nn.Linear(n_val, H * Dv, device=dev)
        self.beta_raw = nn.Parameter(torch.full((H,), 0.4, device=dev))
        self.readout = nn.Linear(H * Dv, n_val, device=dev)

    def encode_k(self, xk):
        return _norm_div(self.key_enc(xk).view(*xk.shape[:-1], self.H, self.Dk))

    def encode_q(self, xk):
        k = self.encode_k(xk)
        u_raw = self.q_shift(xk).view(*xk.shape[:-1], self.H, self.Dk)
        # Gram-Schmidt remove component along k so q has exact realistic cosine ~0.76 with k AND large orthogonal component!
        u_orth = _norm_div(u_raw - (u_raw * k).sum(dim=-1, keepdim=True) * k)
        return _norm_div(self.q_cos * k + self.q_sin * u_orth)

    def encode_v(self, xv):
        return torch.tanh(self.val_enc(xv).view(*xv.shape[:-1], self.H, self.Dv))

    def beta_h(self):
        return torch.sigmoid(self.beta_raw)


def _enc_comp_keys(arr, dev):
    x = np.zeros((*arr.shape, 32), dtype=np.float32)
    xf = x.reshape(-1, 32)
    idx = np.arange(arr.size)
    xf[idx, (arr // 16).reshape(-1)] = 1.0
    xf[idx, 16 + (arr % 16).reshape(-1)] = 1.0
    return torch.from_numpy(x).to(dev)


def run_ctrl_e2(seed, dev, updates=700):
    """Train asymmetric crossbar (H=4, Dk=32, Dv=32) on TRAIN_KEYS, then evaluate E2 on strictly HELD_KEYS:
      1. Heavy chatter survival (0..2,000 unrelated writes): unprotected vs read-query P vs write-key P across ridges a!
      2. Room-exhaustion sweep: N_prot = 0..64 protected facts -> protected recall, fresh new-fact learning, trace(P)/Dk!
    """
    all_k = np.arange(256)
    hm = np.zeros(256, dtype=bool)
    hm[np.random.default_rng(20261214).choice(256, 64, replace=False)] = True
    train_keys = all_k[~hm]
    held_keys = all_k[hm]

    net = AsymmetricCrossbarNet(seed, dev).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=4e-3)
    rng = np.random.default_rng(32000 + seed * 41)
    t0 = time.perf_counter()
    print(f"[E2 PartA AsymmetricCrossbar s{seed}] H=4 Dk=32 Dv=32 training {updates} upd...", flush=True)

    for u in range(updates):
        net.train()
        frac = u / max(1, updates)
        for g in opt.param_groups:
            g["lr"] = 4e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * frac)))
        B = 64
        nf = int(rng.integers(8, 21))
        f_k = np.stack([rng.choice(train_keys, nf, replace=False) for _ in range(B)])
        f_v = rng.integers(0, 16, size=(B, nf))
        xk = _enc_comp_keys(f_k, dev)
        xv = F.one_hot(torch.from_numpy(f_v).long().to(dev), 16).float()
        k = net.encode_k(xk)
        q = net.encode_q(xk)
        v = net.encode_v(xv)
        bh = net.beta_h()[None, None, :].expand(B, nf, 4)
        gh = torch.ones_like(bh)
        # Write all nf facts, then query all nf facts with distinct read queries q!
        _, M = m3v1.chunked_delta_rule(k, v, q, bh, gh, chunk=16)
        r = torch.einsum("bhvk,bnhk->bnhv", M, q).reshape(B, nf, -1)
        lg = net.readout(r)
        loss = F.cross_entropy(lg.reshape(-1, 16), torch.from_numpy(f_v).long().to(dev).reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    net.eval()
    with torch.no_grad():
        # Verify average cos(k, q) on HELD_KEYS
        hk_t = _enc_comp_keys(held_keys, dev)
        cos_kq = float((net.encode_k(hk_t) * net.encode_q(hk_t)).sum(dim=-1).mean())
        bh_eval = net.beta_h()
        ones_g = torch.ones(1, 4, device=dev)

        # ---- 1. Heavy Chatter Survival Sweep (N_prot = 4 corrected facts, D = 0..2,000 unrelated chatter writes)
        delays = (0, 10, 50, 200, 500, 1000, 2000)
        n_ep = 128
        n_prot = 4
        modes = [
            ("unprotected", None, 0.01),
            ("read_q_a0.005", "q", 0.005),
            ("read_q_a0.01", "q", 0.01),
            ("read_q_a0.05", "q", 0.05),
            ("read_q_a0.2", "q", 0.2),
            ("write_k_a0.01", "k", 0.01),
        ]
        chatter_results = {}
        ev_rng = np.random.default_rng(77000 + seed * 17)
        # Shared episodes across all modes for exact paired comparison!
        ep_prot_k = np.stack([ev_rng.choice(held_keys, n_prot, replace=False) for _ in range(n_ep)])
        ep_old_v = ev_rng.integers(0, 16, size=(n_ep, n_prot))
        ep_new_v = (ep_old_v + ev_rng.integers(1, 16, size=(n_ep, n_prot))) % 16
        max_d = max(delays)
        ep_chat_k = ev_rng.choice(train_keys, size=(n_ep, max_d))
        ep_chat_v = ev_rng.integers(0, 16, size=(n_ep, max_d))

        xk_p = _enc_comp_keys(ep_prot_k, dev)
        k_p = net.encode_k(xk_p)
        q_p = net.encode_q(xk_p)
        v_old = net.encode_v(F.one_hot(torch.from_numpy(ep_old_v).long().to(dev), 16).float())
        v_new = net.encode_v(F.one_hot(torch.from_numpy(ep_new_v).long().to(dev), 16).float())
        y_new = torch.from_numpy(ep_new_v).long().to(dev)
        y_old = torch.from_numpy(ep_old_v).long().to(dev)

        k_ch_all = net.encode_k(_enc_comp_keys(ep_chat_k, dev))
        v_ch_all = net.encode_v(F.one_hot(torch.from_numpy(ep_chat_v).long().to(dev), 16).float())
        bh_b = bh_eval[None, :].expand(n_ep, 4)
        gh_b = torch.ones(n_ep, 4, device=dev)

        for mname, vec_kind, ridge_a in modes:
            M = torch.zeros(n_ep, 4, 32, 32, device=dev)
            # Store original facts, then apply corrections!
            for i in range(n_prot):
                M, _ = m3v1.step_delta_one(M, k_p[:, i], v_old[:, i], q_p[:, i], bh_b, gh_b)
            # Apply strong correction write (beta=0.95 to cleanly overwrite old value) & protect!
            P = init_projector(n_ep, 4, 32, dev) if vec_kind is not None else None
            b_corr = torch.full((n_ep, 4), 0.95, device=dev)
            for i in range(n_prot):
                # Correction writes with current P (so earlier protected corrections aren't harmed either!)
                M, _ = step_delta_nullspace(M, k_p[:, i], v_new[:, i], q_p[:, i], b_corr, gh_b, P=P)
                if vec_kind == "q":
                    P = sherman_morrison_update(P, q_p[:, i], a=ridge_a)
                elif vec_kind == "k":
                    P = sherman_morrison_update(P, k_p[:, i], a=ridge_a)

            curve = {}
            cur_d = 0
            for d in delays:
                for t in range(cur_d, d):
                    M, _ = step_delta_nullspace(M, k_ch_all[:, t], v_ch_all[:, t], k_ch_all[:, t], bh_b, gh_b, P=P)
                cur_d = d
                r = torch.einsum("bhvk,bnhk->bnhv", M, q_p).reshape(n_ep, n_prot, -1)
                pred = net.readout(r).argmax(-1)
                acc_new = round(100.0 * float((pred == y_new).float().mean()), 2)
                acc_old = round(100.0 * float((pred == y_old).float().mean()), 2)
                curve[str(d)] = dict(new_pct=acc_new, old_pct=acc_old)
            chatter_results[mname] = curve
            print(f"  [E2 chatter s{seed} {mname:14s}] D0={curve['0']['new_pct']:5.1f}% D50={curve['50']['new_pct']:5.1f}% "
                  f"D500={curve['500']['new_pct']:5.1f}% D1000={curve['1000']['new_pct']:5.1f}% D2000={curve['2000']['new_pct']:5.1f}%",
                  flush=True)

        # ---- 2. Exact Room-Exhaustion Capacity Sweep (N_prot = 0..64, fresh new-fact learning of 8 unseen facts!)
        n_prot_grid = (0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64)
        n_fresh = 8
        n_ep_c = 64
        cap_results = {}
        for ridge_a in (0.01, 0.05):
            grid_out = {}
            for np_cnt in n_prot_grid:
                crng = np.random.default_rng(99000 + seed * 100 + np_cnt)
                # Use HELD_KEYS for fresh facts (8 keys) and TRAIN_KEYS+HELD_KEYS for up to 64 protected facts (disjoint!)
                ep_fresh_k = np.stack([crng.choice(held_keys, n_fresh, replace=False) for _ in range(n_ep_c)])
                ep_fresh_v = crng.integers(0, 16, size=(n_ep_c, n_fresh))
                M = torch.zeros(n_ep_c, 4, 32, 32, device=dev)
                P = init_projector(n_ep_c, 4, 32, dev)
                bh_c = bh_eval[None, :].expand(n_ep_c, 4)
                gh_c = torch.ones(n_ep_c, 4, device=dev)
                b_corr_c = torch.full((n_ep_c, 4), 0.90, device=dev)

                prot_acc = None
                if np_cnt > 0:
                    # Sample np_cnt keys disjoint from ep_fresh_k
                    ep_pk = np.zeros((n_ep_c, np_cnt), dtype=np.int64)
                    for b in range(n_ep_c):
                        avail = np.setdiff1d(all_k, ep_fresh_k[b])
                        ep_pk[b] = crng.choice(avail, np_cnt, replace=False)
                    ep_pv = crng.integers(0, 16, size=(n_ep_c, np_cnt))
                    xpk = _enc_comp_keys(ep_pk, dev)
                    kp = net.encode_k(xpk)
                    qp = net.encode_q(xpk)
                    vp = net.encode_v(F.one_hot(torch.from_numpy(ep_pv).long().to(dev), 16).float())
                    for i in range(np_cnt):
                        M, _ = step_delta_nullspace(M, kp[:, i], vp[:, i], qp[:, i], b_corr_c, gh_c, P=P)
                        P = sherman_morrison_update(P, qp[:, i], a=ridge_a)

                # Remaining subspace fraction = trace(P) / Dk (1.0 when empty -> 0.0 when saturated!)
                rem_rank_frac = round(float(torch.diagonal(P, dim1=-2, dim2=-1).sum(dim=-1).mean() / 32.0), 4)

                # Now try to learn n_fresh NEW unprotected facts into the remaining null space (+ 30 chatter writes!)
                xfk = _enc_comp_keys(ep_fresh_k, dev)
                kf = net.encode_k(xfk)
                qf = net.encode_q(xfk)
                vf = net.encode_v(F.one_hot(torch.from_numpy(ep_fresh_v).long().to(dev), 16).float())
                yf = torch.from_numpy(ep_fresh_v).long().to(dev)
                for i in range(n_fresh):
                    M, _ = step_delta_nullspace(M, kf[:, i], vf[:, i], qf[:, i], bh_c, gh_c, P=P)

                r_f = torch.einsum("bhvk,bnhk->bnhv", M, qf).reshape(n_ep_c, n_fresh, -1)
                fresh_acc = round(100.0 * float((net.readout(r_f).argmax(-1) == yf).float().mean()), 2)

                if np_cnt > 0:
                    # Also verify protected recall AFTER those fresh writes!
                    r_p = torch.einsum("bhvk,bnhk->bnhv", M, qp).reshape(n_ep_c, np_cnt, -1)
                    yp = torch.from_numpy(ep_pv).long().to(dev)
                    prot_acc = round(100.0 * float((net.readout(r_p).argmax(-1) == yp).float().mean()), 2)

                grid_out[str(np_cnt)] = dict(
                    fresh_new_pct=fresh_acc, protected_pct=prot_acc, remaining_rank_frac=rem_rank_frac,
                )
            cap_results[f"a={ridge_a}"] = grid_out
            # Find saturation knees (<80% and <50% fresh learning)
            k80 = next((n for n in n_prot_grid if grid_out[str(n)]["fresh_new_pct"] < 80.0), None)
            k50 = next((n for n in n_prot_grid if grid_out[str(n)]["fresh_new_pct"] < 50.0), None)
            print(f"  [E2 room s{seed} a={ridge_a}] fresh@0={grid_out['0']['fresh_new_pct']}% @16={grid_out['16']['fresh_new_pct']}% "
                  f"@24={grid_out['24']['fresh_new_pct']}% @32={grid_out['32']['fresh_new_pct']}% @48={grid_out['48']['fresh_new_pct']}% "
                  f"(knee<80%: N={k80}, knee<50%: N={k50}, rem_rank@32={grid_out['32']['remaining_rank_frac']})", flush=True)

    res = dict(
        seed=seed, H=4, Dk=32, Dv=32, cos_kq_held=round(cos_kq, 4),
        seconds=round(time.perf_counter() - t0, 1),
        chatter_survival=chatter_results,
        room_exhaustion=cap_results,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"e2_ctrl_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


# ------------------------------------------------------------------------------------ Part B: Live 1.96M M3 v2c LM
class NullSpaceLMWrapper:
    """Wraps a trained 1.96M HybridMemoryCMOSLM v2c checkpoint with live per-head Sherman-Morrison projectors
    P_ctx (4x32x32) and P_sp (4x32x32) on M_ctx and M_spell — ZERO retraining!
    Supports:
      - mode='unprotected': standard M3 v2c
      - mode='e2_pure_q':   k -> P k on M_ctx & M_spell, C = sum q q^T (native gamma)
      - mode='e2_shield_q': k -> P k + subspace decay protection on M_ctx & M_spell, C = sum q q^T
      - mode='e2_shield_k': ablation building C = sum k k^T (write keys instead of read queries!)
    Optionally disables DGHopfieldEngram (`crossbar_only=True`) to isolate pure crossbar protection vs full LM.
    """

    def __init__(self, net, B, dev, mode="e2_shield_q", ridge_a=0.01, crossbar_only=False):
        self.net, self.B, self.dev = net, B, dev
        self.mode, self.ridge_a, self.crossbar_only = mode, ridge_a, crossbar_only
        self.S_rate = 4
        self.temp = an.ANSWER_TEMP
        with torch.no_grad():
            self.P_phys = net.physical(torch.float32)
            self.st = net.start(B, dtype=torch.float32)
            self.P_ctx = None if mode == "unprotected" else init_projector(B, net.h_ctx, net.dk_ctx, dev)
            self.P_sp = None if mode == "unprotected" else init_projector(B, net.h_sp, net.dk_sp, dev)
            self.last_ctx_k = None
            self.last_ctx_q = None
            self.last_sp_k = None
            self.last_sp_q = None

    def clone(self):
        cp = NullSpaceLMWrapper(self.net, self.B, self.dev, self.mode, self.ridge_a, self.crossbar_only)
        cp.st = {k: v.clone() for k, v in self.st.items()}
        cp.P_ctx = None if self.P_ctx is None else self.P_ctx.clone()
        cp.P_sp = None if self.P_sp is None else self.P_sp.clone()
        return cp

    @torch.no_grad()
    def feed(self, ch, mask=None, protect_step=False):
        """Step one character with optional Sherman-Morrison protection of this step's read query q (or write key k)."""
        net = self.net
        P = self.P_phys
        dtype = P["dtype"]
        S = self.S_rate
        dt = CHAR_S / S
        st = self.st
        B = self.B

        dt_log = torch.log(st["pend"].to(dtype) + 1.0)
        I_in = net._in_current(ch.clamp(min=0), dt_log, P)

        v_in, v1, v2, v3 = st["v_in"], st["v1"], st["v2"], st["v3"]
        in_m, l1_m, l2_m, l3_m = [], [], [], []
        for _ in range(S):
            v_in_n = net._rc_step_one(I_in, v_in, P["g_in"], P["C_in"], dt)
            m_in = 0.5 * (v_in + v_in_n)
            v1_n = net.L1.step_one(net._src_gates([m_in], [0], dtype), v1, dt, P["L1"])
            m1 = 0.5 * (v1 + v1_n)
            v2_n = net.L2.step_one(net._src_gates([m_in, m1], [0, 1], dtype), v2, dt, P["L2"])
            m2 = 0.5 * (v2 + v2_n)
            v3_n = net.L3.step_one(net._src_gates([m_in, m1, m2], [0, 1, 2], dtype), v3, dt, P["L3"])
            m3 = 0.5 * (v3 + v3_n)
            v_in, v1, v2, v3 = v_in_n, v1_n, v2_n, v3_n
            in_m.append(m_in); l1_m.append(m1); l2_m.append(m2); l3_m.append(m3)

        shield = self.mode in ("e2_shield_q", "e2_shield_k")
        kc, uc, qc, bc, gc = net._ctx_params(v3, v_in)
        M_ctx_new, r_ctx_raw = step_delta_nullspace(st["M_ctx"], kc, uc, qc, bc, gc, P=self.P_ctx, shield_decay=shield)
        rec_delta = torch.sigmoid(2.0 * net.ctx_out(r_ctx_raw.reshape(B, -1)))

        k_e_cur, vc_e_cur, qc_e, gw_e_cur = net._eng_write_params(v3, v_in)
        tau, bqc, bqs, wrc, wrs, nc, ns, dec, P_norm = net._eng_scalars(dtype)
        hp_f = st["has_prev"].to(dtype)
        gw_eff = st["prev_gw_eng"] * hp_f[:, None]
        alpha, _ = net._eng_alpha(st["prev_k_eng"], gw_eff, tau, P_norm)
        a3 = alpha[:, :, None]
        v_ch_tgt = F.one_hot(ch.clamp(min=0), net.V).to(dtype)
        E_K_new = (1.0 - a3) * st["E_K"] + a3 * st["prev_k_eng"][:, None, :]
        E_Vc_new = (1.0 - a3) * st["E_Vc"] + a3 * st["prev_vc_eng"][:, None, :]
        E_Vch_new = (1.0 - a3) * st["E_Vch"] + a3 * v_ch_tgt[:, None, :]
        E_occ_new = (1.0 - alpha) * st["E_occ"] + alpha
        E_rec_new = (1.0 - alpha) * (1.0 - dec * gw_eff) * st["E_rec"] + alpha
        if self.crossbar_only:
            rec_eng = torch.full((B, 16), 0.5, device=self.dev, dtype=dtype)
        else:
            r_eng_c_raw = net._boltzmann_read(E_K_new, E_Vc_new, E_occ_new, E_rec_new, qc_e, bqc, wrc, nc)
            rec_eng = torch.sigmoid(2.0 * net.eng_ctx_out(r_eng_c_raw))

        I_ln = torch.cat([rec_delta, rec_eng], dim=-1) * P["k_ln"]
        v_ln, v4, v_out = st["v_ln"], st["v4"], st["v_out"]
        for s in range(S):
            m_in, m1, m2, m3 = in_m[s], l1_m[s], l2_m[s], l3_m[s]
            v_ln_n = net._rc_step_one(I_ln, v_ln, P["g_ln"], P["C_ln"], dt)
            m_ln = 0.5 * (v_ln + v_ln_n)
            v4_n = net.L4.step_one(net._src_gates([m_in, m1, m2, m3, m_ln], [0, 1, 2, 3, 4], dtype), v4, dt, P["L4"])
            m4 = 0.5 * (v4 + v4_n)
            v_out = net.Lout.step_one(net._src_gates([m_in, m1, m2, m3, m_ln, m4], [0, 1, 2, 3, 4, 5], dtype), v_out, dt, P["Lout"])
            v_ln, v4 = v_ln_n, v4_n

        qs_e = _norm_div(net.eng_qs(torch.cat([v4, v_in], dim=-1)))
        r_eng_sp = (torch.zeros(B, net.V, device=self.dev, dtype=dtype) if self.crossbar_only
                    else net._boltzmann_read(E_K_new, E_Vch_new, E_occ_new, E_rec_new, qs_e, bqs, wrs, ns))

        k_sp_cur, q_sp, b_sp, g_sp, hw = net._sp_params(v3, v4, v_in, hp_f)
        v_tgt_sp = v_ch_tgt[:, None, :].expand(B, net.h_sp, net.V)
        M_sp_new, r_sp_raw = step_delta_nullspace(st["M_sp"], st["prev_k_sp"], v_tgt_sp, q_sp, b_sp, g_sp,
                                                  P=self.P_sp, shield_decay=shield)
        r_delta_sp = torch.einsum("bh,bhv->bv", hw, r_sp_raw)

        new = dict(
            v_in=v_in, v1=v1, v2=v2, v3=v3, v_ln=v_ln, v4=v4, v_out=v_out,
            pend=torch.zeros_like(st["pend"]),
            M_ctx=M_ctx_new,
            E_K=E_K_new, E_Vc=E_Vc_new, E_Vch=E_Vch_new, E_occ=E_occ_new, E_rec=E_rec_new,
            prev_k_eng=k_e_cur, prev_vc_eng=vc_e_cur, prev_gw_eng=gw_e_cur,
            M_sp=M_sp_new, prev_k_sp=k_sp_cur,
            has_prev=torch.ones_like(st["has_prev"]),
            r_eng_sp=r_eng_sp, r_delta_sp=r_delta_sp,
        )
        if mask is not None:
            new = {k: torch.where(mask.view(-1, *([1] * (t.dim() - 1))), t, st[k]) for k, t in new.items()}
        self.st = new
        self.last_ctx_k, self.last_ctx_q = kc, qc
        self.last_sp_k, self.last_sp_q = st["prev_k_sp"], q_sp

        if protect_step and self.P_ctx is not None:
            use_k = self.mode == "e2_shield_k"
            vc_p = kc if use_k else qc
            vs_p = st["prev_k_sp"] if use_k else q_sp
            P_ctx_n = sherman_morrison_update(self.P_ctx, vc_p, a=self.ridge_a)
            P_sp_n = sherman_morrison_update(self.P_sp, vs_p, a=self.ridge_a)
            if mask is not None:
                m4d = mask.view(-1, 1, 1, 1)
                self.P_ctx = torch.where(m4d, P_ctx_n, self.P_ctx)
                self.P_sp = torch.where(m4d, P_sp_n, self.P_sp)
            else:
                self.P_ctx, self.P_sp = P_ctx_n, P_sp_n

    def silence(self, n):
        if n > 0:
            self.st["pend"] = self.st["pend"] + int(n)

    def logits(self):
        return self.net.logits(self.st)

    def probs(self):
        return torch.softmax(self.logits() / self.temp, dim=-1)


@torch.no_grad()
def run_lm_e2(seed, dev):
    """Part B: Test E2 directly on trained 1.96M M3 v2c seed checkpoint (ZERO retraining!):
      1. Batched 4-mode comparison (unprotected, e2_pure_q, e2_shield_q, e2_shield_k) on UNGAMEABLE
         novel-override corrections (question paired with swapped-subject answer -> ZERO static-weight shortcut!)
         across 0, 10, 50, 100 unrelated chatter turns (~0..7,000 chars!), testing BOTH crossbar-only and full LM!
         Also measures true live-LM cos(k_ctx, q_ctx) and cos(k_sp, q_sp)!
      2. Incremental room-exhaustion sweep N_prot in {0, 2, 4, 8, 16, 24, 32, 48} protected turns -> fresh-question
         M2 recall & remaining subspace trace(P)/Dk!
    """
    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    ck = torch.load(WORK / f"native_hybrid_v2c_turns12_s{seed}.pt", map_location=dev, weights_only=False)
    net = m3v2.build_net(vocab.size, seed, dev, width=ck["W"], rev="v2c").to(dev)
    net.load_state_dict(ck["model"])
    net.eval()

    T_p = [q for q in tests if q["set"] == "new pairing"]
    T_eval = T_p[:32]
    B = len(T_eval)
    # Novel-override corrections: pair each question with an unrelated subject's answer (zero static-weight cheat!)
    corr_answers = [T_p[(i + 7) % B]["answer"] for i in range(B)]
    corr_words = [T_p[(i + 7) % B]["words"] for i in range(B)]

    pool_qa = [(q["q"], q["answer"], set(w.lower() for w in q["words"])) for q in T_p]
    rng = np.random.default_rng(66000 + seed * 29)
    t0 = time.perf_counter()

    # Prebuild 100 unrelated chatter turns per episode (~6,500-7,500 chars!)
    turn_counts = (0, 10, 50, 100)
    max_turns = max(turn_counts)
    chatter_turns = []
    for _ in range(max_turns):
        batch_lines = []
        for idx_i, item in enumerate(T_eval):
            bad = set(w.lower() for w in item["words"]) | set(w.lower() for w in corr_words[idx_i])
            while True:
                qu, au, wu = pool_qa[int(rng.integers(len(pool_qa)))]
                if not (wu & bad):
                    batch_lines.append(f"{qu}\n{au}\n")
                    break
        chatter_turns.append(batch_lines)

    modes = ("unprotected", "e2_pure_q", "e2_shield_q", "e2_shield_k")
    n_modes = len(modes)

    # Fast 4-mode batched stepper (runs all 4 modes simultaneously on GPU -> 4x faster, exact bitwise match!)
    def _batched_eval(cb_only):
        B4 = n_modes * B
        P_phys = net.physical(torch.float32)
        dtype = P_phys["dtype"]
        st = net.start(B4, dtype=dtype)
        P_ctx = init_projector(B4, net.h_ctx, net.dk_ctx, dev, dtype=dtype)
        P_sp = init_projector(B4, net.h_sp, net.dk_sp, dev, dtype=dtype)
        # Per-row mode flags: 0=unprot, 1=pure_q, 2=shield_q, 3=shield_k
        use_proj = torch.cat([torch.zeros(B, dtype=torch.bool, device=dev),
                              torch.ones(3 * B, dtype=torch.bool, device=dev)])
        use_shield = torch.cat([torch.zeros(2 * B, dtype=torch.bool, device=dev),
                                torch.ones(2 * B, dtype=torch.bool, device=dev)])
        use_k_prot = torch.cat([torch.zeros(3 * B, dtype=torch.bool, device=dev),
                                torch.ones(B, dtype=torch.bool, device=dev)])
        S = 4
        dt = CHAR_S / S
        cos_ctx_list, cos_sp_list = [], []

        def _step_all(ch_b, mask_b=None, prot_mask_b=None):
            nonlocal st, P_ctx, P_sp
            ch4 = ch_b.repeat(n_modes)
            msk4 = None if mask_b is None else mask_b.repeat(n_modes)
            dt_log = torch.log(st["pend"].to(dtype) + 1.0)
            I_in = net._in_current(ch4.clamp(min=0), dt_log, P_phys)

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
            kc_proj = torch.where(use_proj[:, None, None], torch.einsum("bhij,bhj->bhi", P_ctx, kc), kc)
            M_ctx_dec = torch.where(
                use_shield[:, None, None, None],
                st["M_ctx"] - (1.0 - gc)[..., None, None] * torch.einsum("bhvj,bhjk->bhvk", st["M_ctx"], P_ctx),
                gc[..., None, None] * st["M_ctx"],
            )
            pred_c = torch.einsum("bhvk,bhk->bhv", M_ctx_dec, kc)
            M_ctx_n = M_ctx_dec + bc[..., None, None] * torch.einsum("bhv,bhk->bhvk", uc - pred_c, kc_proj)
            r_ctx_raw = torch.einsum("bhvk,bhk->bhv", M_ctx_n, qc)
            rec_delta = torch.sigmoid(2.0 * net.ctx_out(r_ctx_raw.reshape(B4, -1)))

            k_e_cur, vc_e_cur, qc_e, gw_e_cur = net._eng_write_params(v3, v_in)
            tau, bqc, bqs, wrc, wrs, nc, ns, dec, P_norm = net._eng_scalars(dtype)
            hp_f = st["has_prev"].to(dtype)
            gw_eff = st["prev_gw_eng"] * hp_f[:, None]
            alpha, _ = net._eng_alpha(st["prev_k_eng"], gw_eff, tau, P_norm)
            a3 = alpha[:, :, None]
            v_ch_tgt = F.one_hot(ch4.clamp(min=0), net.V).to(dtype)
            E_K_n = (1.0 - a3) * st["E_K"] + a3 * st["prev_k_eng"][:, None, :]
            E_Vc_n = (1.0 - a3) * st["E_Vc"] + a3 * st["prev_vc_eng"][:, None, :]
            E_Vch_n = (1.0 - a3) * st["E_Vch"] + a3 * v_ch_tgt[:, None, :]
            E_occ_n = (1.0 - alpha) * st["E_occ"] + alpha
            E_rec_n = (1.0 - alpha) * (1.0 - dec * gw_eff) * st["E_rec"] + alpha
            if cb_only:
                rec_eng = torch.full((B4, 16), 0.5, device=dev, dtype=dtype)
            else:
                r_eng_c_raw = net._boltzmann_read(E_K_n, E_Vc_n, E_occ_n, E_rec_n, qc_e, bqc, wrc, nc)
                rec_eng = torch.sigmoid(2.0 * net.eng_ctx_out(r_eng_c_raw))

            I_ln = torch.cat([rec_delta, rec_eng], dim=-1) * P_phys["k_ln"]
            v_ln, v4, v_out = st["v_ln"], st["v4"], st["v_out"]
            for s_i in range(S):
                m_in, m1, m2, m3 = in_m[s_i], l1_m[s_i], l2_m[s_i], l3_m[s_i]
                v_ln_n = net._rc_step_one(I_ln, v_ln, P_phys["g_ln"], P_phys["C_ln"], dt)
                m_ln = 0.5 * (v_ln + v_ln_n)
                v4_n = net.L4.step_one(net._src_gates([m_in, m1, m2, m3, m_ln], [0, 1, 2, 3, 4], dtype), v4, dt, P_phys["L4"])
                m4 = 0.5 * (v4 + v4_n)
                v_out = net.Lout.step_one(net._src_gates([m_in, m1, m2, m3, m_ln, m4], [0, 1, 2, 3, 4, 5], dtype), v_out, dt, P_phys["Lout"])
                v_ln, v4 = v_ln_n, v4_n

            qs_e = _norm_div(net.eng_qs(torch.cat([v4, v_in], dim=-1)))
            r_eng_sp = (torch.zeros(B4, net.V, device=dev, dtype=dtype) if cb_only
                        else net._boltzmann_read(E_K_n, E_Vch_n, E_occ_n, E_rec_n, qs_e, bqs, wrs, ns))

            k_sp_cur, q_sp, b_sp, g_sp, hw = net._sp_params(v3, v4, v_in, hp_f)
            k_sp_prev = st["prev_k_sp"]
            v_tgt_sp = v_ch_tgt[:, None, :].expand(B4, net.h_sp, net.V)
            ksp_proj = torch.where(use_proj[:, None, None], torch.einsum("bhij,bhj->bhi", P_sp, k_sp_prev), k_sp_prev)
            M_sp_dec = torch.where(
                use_shield[:, None, None, None],
                st["M_sp"] - (1.0 - g_sp)[..., None, None] * torch.einsum("bhvj,bhjk->bhvk", st["M_sp"], P_sp),
                g_sp[..., None, None] * st["M_sp"],
            )
            pred_s = torch.einsum("bhvk,bhk->bhv", M_sp_dec, k_sp_prev)
            M_sp_n = M_sp_dec + b_sp[..., None, None] * torch.einsum("bhv,bhk->bhvk", v_tgt_sp - pred_s, ksp_proj)
            r_sp_raw = torch.einsum("bhvk,bhk->bhv", M_sp_n, q_sp)
            r_delta_sp = torch.einsum("bh,bhv->bv", hw, r_sp_raw)

            new = dict(
                v_in=v_in, v1=v1, v2=v2, v3=v3, v_ln=v_ln, v4=v4, v_out=v_out,
                pend=torch.zeros_like(st["pend"]), M_ctx=M_ctx_n,
                E_K=E_K_n, E_Vc=E_Vc_n, E_Vch=E_Vch_n, E_occ=E_occ_n, E_rec=E_rec_n,
                prev_k_eng=k_e_cur, prev_vc_eng=vc_e_cur, prev_gw_eng=gw_e_cur,
                M_sp=M_sp_n, prev_k_sp=k_sp_cur, has_prev=torch.ones_like(st["has_prev"]),
                r_eng_sp=r_eng_sp, r_delta_sp=r_delta_sp,
            )
            if msk4 is not None:
                new = {k: torch.where(msk4.view(-1, *([1] * (t.dim() - 1))), t, st[k]) for k, t in new.items()}
            st = new

            if prot_mask_b is not None and bool(prot_mask_b.any()):
                pm4 = prot_mask_b.repeat(n_modes) & use_proj
                vc_p = torch.where(use_k_prot[:, None, None], kc, qc)
                vs_p = torch.where(use_k_prot[:, None, None], k_sp_prev, q_sp)
                P_ctx = torch.where(pm4.view(-1, 1, 1, 1), sherman_morrison_update(P_ctx, vc_p, 0.01), P_ctx)
                P_sp = torch.where(pm4.view(-1, 1, 1, 1), sherman_morrison_update(P_sp, vs_p, 0.01), P_sp)
                cos_ctx_list.append(float((kc[:B] * qc[:B]).sum(-1).mean()))
                cos_sp_list.append(float((k_sp_prev[:B] * q_sp[:B]).sum(-1).mean()))

        def _feed_lines(lines, protect_last=False, protect_first_n=0):
            encs = [vocab.encode(s) for s in lines]
            ml = max(len(a) for a in encs)
            for ci in range(ml):
                ids = torch.tensor([int(a[ci]) if ci < len(a) else 0 for a in encs], dtype=torch.long, device=dev)
                msk = torch.tensor([ci < len(a) for a in encs], dtype=torch.bool, device=dev)
                pm = None
                if protect_last:
                    pm = torch.tensor([ci == len(a) - 1 for a in encs], dtype=torch.bool, device=dev)
                elif protect_first_n > 0 and ci < protect_first_n:
                    pm = msk
                _step_all(ids, mask_b=msk, prot_mask_b=pm)

        # Teach the NOVEL-OVERRIDE correction 2x, protecting the read queries at '\n' + first 4 answer chars!
        for _ in range(2):
            _feed_lines([q["q"] + "\n" for q in T_eval], protect_last=True)
            _feed_lines([ca + "\n" for ca in corr_answers], protect_first_n=4)

        per_mode = {m: {} for m in modes}
        cur_t = 0
        for tc in turn_counts:
            for ti in range(cur_t, tc):
                _feed_lines(chatter_turns[ti])
            cur_t = tc
            # Snapshot state, query all B items simultaneously across all 4 modes!
            saved = ({k: v.clone() for k, v in st.items()}, P_ctx.clone(), P_sp.clone())
            _feed_lines([q["q"] + "\n" for q in T_eval])
            # Teacher-forced bpc on BOTH corrected answer AND original answer
            for label, target_list in (("corr_bpc", corr_answers), ("orig_bpc", [q["answer"] for q in T_eval])):
                st_q = {k: v.clone() for k, v in st.items()}
                pc_q, ps_q = P_ctx.clone(), P_sp.clone()
                encs = [vocab.encode(s) for s in target_list]
                ml = max(len(a) for a in encs)
                nll_m = torch.zeros(n_modes, device=dev)
                ch_m = 0
                for ci in range(ml):
                    lp = F.log_softmax(net.logits(st), dim=-1)
                    ids = torch.tensor([int(a[ci]) if ci < len(a) else 0 for a in encs], dtype=torch.long, device=dev)
                    msk = torch.tensor([ci < len(a) for a in encs], dtype=torch.bool, device=dev)
                    ids4 = ids.repeat(n_modes)
                    msk4 = msk.repeat(n_modes)
                    losses = -lp[torch.arange(B4, device=dev), ids4] * msk4.float()
                    nll_m += losses.view(n_modes, B).sum(dim=1)
                    ch_m += int(msk.sum().item())
                    _step_all(ids, mask_b=msk)
                for mi, mn in enumerate(modes):
                    per_mode[mn].setdefault(str(tc), {})[label] = round(float(nll_m[mi]) / (max(1, ch_m) * rm.LN2), 4)
                st, P_ctx, P_sp = st_q, pc_q, ps_q
            # Also free-generation recall of corrected subject words!
            gen = torch.Generator(device=dev).manual_seed(4200 + seed * 100 + tc)
            # Lightweight batched greedy/temp generation (up to 40 chars)
            gen_chars = [[] for _ in range(B4)]
            done = torch.zeros(B4, dtype=torch.bool, device=dev)
            NL_id = int(vocab.encode("\n")[0])
            for _ in range(40):
                probs = torch.softmax(net.logits(st) / an.ANSWER_TEMP, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
                for r_i in range(B4):
                    if not done[r_i]:
                        cid = int(nxt[r_i])
                        if cid == NL_id:
                            done[r_i] = True
                        else:
                            gen_chars[r_i].append(vocab.decode([cid]))
                if bool(done.all()):
                    break
                # Step all 4 modes with their own generated chars (no P update during generation)
                # Use per-row stepping cleanly via direct call
                dt_log = torch.log(st["pend"].to(dtype) + 1.0)
                I_in = net._in_current(nxt, dt_log, P_phys)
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
                kc_proj = torch.where(use_proj[:, None, None], torch.einsum("bhij,bhj->bhi", P_ctx, kc), kc)
                M_ctx_dec = torch.where(use_shield[:, None, None, None],
                                        st["M_ctx"] - (1.0 - gc)[..., None, None] * torch.einsum("bhvj,bhjk->bhvk", st["M_ctx"], P_ctx),
                                        gc[..., None, None] * st["M_ctx"])
                M_ctx_n = M_ctx_dec + bc[..., None, None] * torch.einsum("bhv,bhk->bhvk", uc - torch.einsum("bhvk,bhk->bhv", M_ctx_dec, kc), kc_proj)
                rec_delta = torch.sigmoid(2.0 * net.ctx_out(torch.einsum("bhvk,bhk->bhv", M_ctx_n, qc).reshape(B4, -1)))
                k_e_cur, vc_e_cur, qc_e, gw_e_cur = net._eng_write_params(v3, v_in)
                tau, bqc, bqs, wrc, wrs, nc, ns, dec, P_norm = net._eng_scalars(dtype)
                hp_f = st["has_prev"].to(dtype)
                gw_eff = st["prev_gw_eng"] * hp_f[:, None]
                alpha, _ = net._eng_alpha(st["prev_k_eng"], gw_eff, tau, P_norm)
                a3 = alpha[:, :, None]
                v_ch_tgt = F.one_hot(nxt, net.V).to(dtype)
                E_K_n = (1.0 - a3) * st["E_K"] + a3 * st["prev_k_eng"][:, None, :]
                E_Vc_n = (1.0 - a3) * st["E_Vc"] + a3 * st["prev_vc_eng"][:, None, :]
                E_Vch_n = (1.0 - a3) * st["E_Vch"] + a3 * v_ch_tgt[:, None, :]
                E_occ_n = (1.0 - alpha) * st["E_occ"] + alpha
                E_rec_n = (1.0 - alpha) * (1.0 - dec * gw_eff) * st["E_rec"] + alpha
                rec_eng = (torch.full((B4, 16), 0.5, device=dev, dtype=dtype) if cb_only
                           else torch.sigmoid(2.0 * net.eng_ctx_out(net._boltzmann_read(E_K_n, E_Vc_n, E_occ_n, E_rec_n, qc_e, bqc, wrc, nc))))
                I_ln = torch.cat([rec_delta, rec_eng], dim=-1) * P_phys["k_ln"]
                v_ln, v4, v_out = st["v_ln"], st["v4"], st["v_out"]
                for s_i in range(S):
                    m_in, m1, m2, m3 = in_m[s_i], l1_m[s_i], l2_m[s_i], l3_m[s_i]
                    v_ln_n = net._rc_step_one(I_ln, v_ln, P_phys["g_ln"], P_phys["C_ln"], dt)
                    m_ln = 0.5 * (v_ln + v_ln_n)
                    v4_n = net.L4.step_one(net._src_gates([m_in, m1, m2, m3, m_ln], [0, 1, 2, 3, 4], dtype), v4, dt, P_phys["L4"])
                    m4 = 0.5 * (v4 + v4_n)
                    v_out = net.Lout.step_one(net._src_gates([m_in, m1, m2, m3, m_ln, m4], [0, 1, 2, 3, 4, 5], dtype), v_out, dt, P_phys["Lout"])
                    v_ln, v4 = v_ln_n, v4_n
                qs_e = _norm_div(net.eng_qs(torch.cat([v4, v_in], dim=-1)))
                r_eng_sp = (torch.zeros(B4, net.V, device=dev, dtype=dtype) if cb_only
                            else net._boltzmann_read(E_K_n, E_Vch_n, E_occ_n, E_rec_n, qs_e, bqs, wrs, ns))
                k_sp_cur, q_sp, b_sp, g_sp, hw = net._sp_params(v3, v4, v_in, hp_f)
                k_sp_prev = st["prev_k_sp"]
                v_tgt_sp = v_ch_tgt[:, None, :].expand(B4, net.h_sp, net.V)
                ksp_proj = torch.where(use_proj[:, None, None], torch.einsum("bhij,bhj->bhi", P_sp, k_sp_prev), k_sp_prev)
                M_sp_dec = torch.where(use_shield[:, None, None, None],
                                       st["M_sp"] - (1.0 - g_sp)[..., None, None] * torch.einsum("bhvj,bhjk->bhvk", st["M_sp"], P_sp),
                                       g_sp[..., None, None] * st["M_sp"])
                M_sp_n = M_sp_dec + b_sp[..., None, None] * torch.einsum("bhv,bhk->bhvk", v_tgt_sp - torch.einsum("bhvk,bhk->bhv", M_sp_dec, k_sp_prev), ksp_proj)
                r_delta_sp = torch.einsum("bh,bhv->bv", hw, torch.einsum("bhvk,bhk->bhv", M_sp_n, q_sp))
                st = dict(v_in=v_in, v1=v1, v2=v2, v3=v3, v_ln=v_ln, v4=v4, v_out=v_out,
                          pend=torch.zeros_like(st["pend"]), M_ctx=M_ctx_n,
                          E_K=E_K_n, E_Vc=E_Vc_n, E_Vch=E_Vch_n, E_occ=E_occ_n, E_rec=E_rec_n,
                          prev_k_eng=k_e_cur, prev_vc_eng=vc_e_cur, prev_gw_eng=gw_e_cur,
                          M_sp=M_sp_n, prev_k_sp=k_sp_cur, has_prev=torch.ones_like(st["has_prev"]),
                          r_eng_sp=r_eng_sp, r_delta_sp=r_delta_sp)
            for mi, mn in enumerate(modes):
                txts = ["".join(gen_chars[mi * B + r]) for r in range(B)]
                per_mode[mn][str(tc)]["corr_recall_pct"] = rm.pct([an.mentions(a, cw) for a, cw in zip(txts, corr_words)])
                per_mode[mn][str(tc)]["orig_recall_pct"] = rm.pct([an.mentions(a, q["words"]) for a, q in zip(txts, T_eval)])
            st, P_ctx, P_sp = saved

        tag = "crossbar_only" if cb_only else "full_lm"
        for mn in modes:
            c0, c50, c100 = per_mode[mn]["0"], per_mode[mn]["50"], per_mode[mn]["100"]
            print(f"  [E2 LM s{seed} {tag:13s} {mn:11s}] T0: bpc={c0['corr_bpc']}(rec={c0['corr_recall_pct']}%) | "
                  f"T50: bpc={c50['corr_bpc']}(rec={c50['corr_recall_pct']}%) | T100: bpc={c100['corr_bpc']}(rec={c100['corr_recall_pct']}%)",
                  flush=True)
        return dict(cos_kq_ctx=round(float(np.mean(cos_ctx_list)), 4),
                    cos_kq_sp=round(float(np.mean(cos_sp_list)), 4),
                    modes=per_mode)

    lm_chatter = dict(crossbar_only=_batched_eval(True), full_lm=_batched_eval(False))

    # ---- 2. Incremental Live LM Room-Exhaustion Sweep (N_prot = 0..48 protected turns -> fresh-question M2 recall!)
    def _feed_str(wrap, lines, protect_last=False):
        encs = [vocab.encode(s) for s in lines]
        ml = max(len(a) for a in encs)
        for ci in range(ml):
            ids = torch.tensor([int(a[ci]) if ci < len(a) else 0 for a in encs], dtype=torch.long, device=dev)
            msk = torch.tensor([ci < len(a) for a in encs], dtype=torch.bool, device=dev)
            is_last = torch.tensor([ci == len(a) - 1 for a in encs], dtype=torch.bool, device=dev)
            wrap.feed(ids, mask=msk, protect_step=False)
            if protect_last and bool(is_last.any()) and wrap.P_ctx is not None:
                m4d = is_last.view(-1, 1, 1, 1)
                wrap.P_ctx = torch.where(m4d, sherman_morrison_update(wrap.P_ctx, wrap.last_ctx_q, wrap.ridge_a), wrap.P_ctx)
                wrap.P_sp = torch.where(m4d, sherman_morrison_update(wrap.P_sp, wrap.last_sp_q, wrap.ridge_a), wrap.P_sp)

    n_prot_grid = (0, 2, 4, 8, 16, 24, 32, 48)
    T_fresh = T_p[32:64]   # 32 strictly disjoint fresh test questions!
    T_prot_pool = T_p[64:]
    lm_room = {}
    for cb_only in (True, False):
        tag = "crossbar_only" if cb_only else "full_lm"
        lm_room[tag] = {}
        w_inc = NullSpaceLMWrapper(net, len(T_fresh), dev, mode="e2_shield_q", ridge_a=0.01, crossbar_only=cb_only)
        cur_p = 0
        for np_cnt in n_prot_grid:
            for pi in range(cur_p, np_cnt):
                item = T_prot_pool[pi % len(T_prot_pool)]
                _feed_str(w_inc, [item["q"] + "\n"] * len(T_fresh), protect_last=True)
                _feed_str(w_inc, [item["answer"] + "\n"] * len(T_fresh))
            cur_p = np_cnt
            rem_ctx = round(float(torch.diagonal(w_inc.P_ctx, dim1=-2, dim2=-1).sum(dim=-1).mean() / 32.0), 4)
            rem_sp = round(float(torch.diagonal(w_inc.P_sp, dim1=-2, dim2=-1).sum(dim=-1).mean() / 32.0), 4)
            cp = w_inc.clone()
            _feed_str(cp, [q["q"] + "\n" for q in T_fresh])
            gen = torch.Generator(device=dev).manual_seed(5300 + seed * 100 + np_cnt)
            gen_ans = [a for a, _ in rm.say(cp, vocab, dev, gen)]
            fresh_m2 = rm.pct([an.mentions(a, q["words"]) for a, q in zip(gen_ans, T_fresh)])
            fresh_c1 = rm.real_words_pct(gen_ans)
            lm_room[tag][str(np_cnt)] = dict(
                fresh_M2_pct=fresh_m2, fresh_C1_pct=fresh_c1, rem_rank_ctx=rem_ctx, rem_rank_sp=rem_sp,
            )
        print(f"  [E2 LM room s{seed} {tag:13s}] N0={lm_room[tag]['0']['fresh_M2_pct']}% N8={lm_room[tag]['8']['fresh_M2_pct']}% "
              f"N16={lm_room[tag]['16']['fresh_M2_pct']}% N32={lm_room[tag]['32']['fresh_M2_pct']}% N48={lm_room[tag]['48']['fresh_M2_pct']}% "
              f"(rem_ctx@32={lm_room[tag]['32']['rem_rank_ctx']})", flush=True)

    res = dict(seed=seed, seconds=round(time.perf_counter() - t0, 1), lm_chatter=lm_chatter, lm_room=lm_room)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"e2_lm_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def selftest(dev):
    print("=== E2 NULL-SPACE SELFTEST ===", flush=True)
    torch.manual_seed(123)
    B, H, Dk = 3, 4, 32
    a = 0.01
    P_sm = init_projector(B, H, Dk, dev, dtype=torch.float64)
    C = torch.zeros(B, H, Dk, Dk, device=dev, dtype=torch.float64)
    for _ in range(25):
        q = _norm_div(torch.randn(B, H, Dk, device=dev, dtype=torch.float64))
        P_sm = sherman_morrison_update(P_sm, q, a=a)
        C = C + torch.einsum("bhi,bhj->bhij", q, q)
    I = torch.eye(Dk, device=dev, dtype=torch.float64).view(1, 1, Dk, Dk)
    P_exact = a * torch.linalg.inv(a * I + C)
    sm_err = float((P_sm - P_exact).abs().max())
    assert sm_err < 1e-11, f"Sherman-Morrison mismatch vs explicit inverse: {sm_err}"

    # Verify orthogonality on a protected read query q0 when write key k0 != q0
    q0 = _norm_div(torch.randn(B, H, Dk, device=dev, dtype=torch.float64))
    P1 = sherman_morrison_update(init_projector(B, H, Dk, dev, dtype=torch.float64), q0, a=a)
    M = torch.randn(B, H, 16, Dk, device=dev, dtype=torch.float64)
    r_before = torch.einsum("bhvk,bhk->bhv", M, q0)
    for _ in range(20):
        kc = _norm_div(torch.randn(B, H, Dk, device=dev, dtype=torch.float64))
        vc = torch.randn(B, H, 16, device=dev, dtype=torch.float64)
        M, _ = step_delta_nullspace(M, kc, vc, q0, torch.full((B, H), 0.5, dtype=torch.float64, device=dev),
                                    torch.ones(B, H, dtype=torch.float64, device=dev), P=P1)
    r_after = torch.einsum("bhvk,bhk->bhv", M, q0)
    drift = float((r_after - r_before).abs().max())
    assert drift < 0.25, f"Protected readout drifted too much: {drift}"
    print(f"ALL PASS: sm_vs_inv_fp64={sm_err:.2e}  protected_drift_after_20_writes(a=0.01)={drift:.4f}", flush=True)


def digest():
    print("=== E2 NULL-SPACE DIGEST ===", flush=True)
    for s in (1, 2, 3):
        p = OUT / f"e2_ctrl_s{s}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            cs = d["chatter_survival"]
            re = d["room_exhaustion"]["a=0.01"]
            print(f"  PartA s{s} (cos_kq={d['cos_kq_held']}): D1000 unprot={cs['unprotected']['1000']['new_pct']}% | "
                  f"read_q(a=0.01)={cs['read_q_a0.01']['1000']['new_pct']}% | write_k(a=0.01)={cs['write_k_a0.01']['1000']['new_pct']}% || "
                  f"fresh@0={re['0']['fresh_new_pct']}% @16={re['16']['fresh_new_pct']}% @24={re['24']['fresh_new_pct']}% @32={re['32']['fresh_new_pct']}%")
        p2 = OUT / f"e2_lm_s{s}.json"
        if p2.exists():
            d2 = json.loads(p2.read_text(encoding="utf-8"))
            cb = d2["lm_chatter"]["crossbar_only"]["modes"]
            fl = d2["lm_chatter"]["full_lm"]["modes"]
            print(f"  PartB s{s} (cos_ctx={d2['lm_chatter']['full_lm']['cos_kq_ctx']}, cos_sp={d2['lm_chatter']['full_lm']['cos_kq_sp']}) "
                  f"CB-only T100: unprot={cb['unprotected']['100']['corr_bpc']} | shield_q={cb['e2_shield_q']['100']['corr_bpc']} | shield_k={cb['e2_shield_k']['100']['corr_bpc']}")
            print(f"  PartB s{s} Full-LM T100: unprot={fl['unprotected']['100']['corr_bpc']} | shield_q={fl['e2_shield_q']['100']['corr_bpc']} | "
                  f"room N0->32->48={d2['lm_room']['full_lm']['0']['fresh_M2_pct']}%->{d2['lm_room']['full_lm']['32']['fresh_M2_pct']}%->{d2['lm_room']['full_lm']['48']['fresh_M2_pct']}%")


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
        run_ctrl_e2(args.seed, dev)
    elif args.cmd == "lm":
        run_lm_e2(args.seed, dev)
    elif args.cmd == "digest":
        digest()


if __name__ == "__main__":
    main()
