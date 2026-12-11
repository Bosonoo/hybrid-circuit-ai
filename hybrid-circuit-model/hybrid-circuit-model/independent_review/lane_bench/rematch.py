"""Fair rematch: Circuit E with two gates per node (E2) and/or a per-node speed switch (ES, E2S) (11 December 2026).
Pass marks and predictions: pass_marks_rematch.txt (proposal_rematch.md).

Removes two handicaps of remember.py's Circuit E:
  1. E2  : 2 gates per node (exp6 CMOS rising + falling; inputs & recall lanes rising-only), N=762 matching E's
           active trainable count (1,905,574) within 0.5%.
  2. ES  : 1 gate per node + per-node speed switch sigma_i = sigmoid(a_i * v_ctrl + b_i) on 3/4 of inner nodes
           (driven by the other 1/4 controller inner nodes), scaling up, dn, bias, leak, and I together so the
           target voltage stays unchanged and time constant scales by 1 / sigma_i. Starts ~0.95 open at rest.
  3. E2S : both 2 gates per node and per-node speed switch (N=762).

Compatible with remember.py's piecewise CUDA graph Replay (zero edits to remember.py or the 7 fingerprinted files!).

Usage (from lane_bench/):
  python -I -B -u rematch.py selftest
  python -I -B -u rematch.py all --arm E2 --seed 1 [--gpu-mem-gb 2.5]
  python -I -B -u rematch.py all --arm ES --seed 1 [--gpu-mem-gb 2.5]
  python -I -B -u rematch.py all --arm E2S --seed 1 [--gpu-mem-gb 2.5]
"""
import argparse
import dataclasses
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

import answer as an  # noqa: E402
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402
from model.circuit import K_MAX, V_S  # noqa: E402
from model.gpu_circuit import GateCircuit, _logit  # noqa: E402

OUT = HERE / "results" / "rematch"
WORK = rm.WORK                             # checkpoints beside repo, never in it
_TINY = 1e-12
N_1GATE = 1024
N_2GATE = 762                              # active trainable ~1,908k vs E's 1,905,574 (within 0.2%)


class RematchCircuit(nn.Module):
    """Circuit E with gpn in (1, 2) and optional per-node speed switch; exact remember.py Replay API."""

    def __init__(self, arm, V, seed, dev, n_nodes=None, init_sw_open=0.95):
        super().__init__()
        self.arm, self.V = arm, V
        self.gpn = 2 if arm in ("E2", "E2S") else 1
        self.has_switch = arm in ("ES", "E2S")
        self.N = n_nodes or (N_2GATE if self.gpn == 2 else N_1GATE)
        N = self.N
        torch.manual_seed(seed)

        # Build GateCircuit.dense(N, gates_per_node=gpn) using CircuitLM's exact physical conventions
        self.gc = GateCircuit.dense(N, gates_per_node=self.gpn, cap_min=0.002, cap_max=0.5,
                                    seed=seed, device=dev)
        self.in_gain = nn.Parameter(torch.zeros((), dtype=torch.float64, device=dev))
        self.beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float64, device=dev))
        self.lane_gain = nn.Parameter(torch.zeros((), dtype=torch.float64, device=dev))
        self.log_sharp = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float64, device=dev))
        self.log_sharp_copy = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float64, device=dev))
        self.copy_gain = nn.Parameter(torch.tensor(-1.0, dtype=torch.float64, device=dev))

        pick = torch.Generator().manual_seed(seed + 7700)
        inner = (V + torch.randperm(N - 2 * V, generator=pick)).to(dev)
        g = torch.Generator(device=dev).manual_seed(seed + 7701)

        nn_ = rm.N_NOTE
        self.register_buffer("lanes", inner[:nn_].clone())
        self.register_buffer("key", inner[nn_:2 * nn_].clone())
        self.register_buffer("val", inner[2 * nn_:3 * nn_].clone())
        self.register_buffer("qry", inner[3 * nn_:4 * nn_].clone())
        self.register_buffer("cqry", inner[4 * nn_:5 * nn_].clone())

        # Free inner nodes (excluding lanes) for controller / switched split if has_switch
        free_inner = inner[nn_:]
        n_ctrl = len(free_inner) // 4
        sw_nodes = free_inner[n_ctrl:]
        # Each controller drives 3 switched nodes (round-robin if remainder)
        ctrl_idx = free_inner[:n_ctrl][torch.arange(len(sw_nodes), device=dev) % n_ctrl]
        self.register_buffer("sw_nodes", sw_nodes.clone())
        self.register_buffer("sw_ctrl", ctrl_idx.clone())
        if self.has_switch:
            # sigma_i = sigmoid(sw_a * v_ctrl + sw_b) -> at v_ctrl = 0.5, sigma_i = init_sw_open (~0.95)
            b_val = _logit(init_sw_open) - 8.0 * 0.5
            self.sw_a = nn.Parameter(torch.full((len(sw_nodes),), 8.0, dtype=torch.float64, device=dev))
            self.sw_b = nn.Parameter(torch.full((len(sw_nodes),), b_val, dtype=torch.float64, device=dev))
        else:
            self.sw_a = self.sw_b = None

        self.sw_override = None                        # selftest only: fixed scalar sigma (e.g. 1.0, 0.0, 0.25)
        self.sw_trace = None                           # diagnostics only: list of mean/median sigma

        with torch.no_grad():
            gc = self.gc
            # Mask inputs (rows 0..V-1) and recall lanes (rows self.lanes) as ungated
            D = self.gpn * N
            mask = torch.ones(N, D, device=dev, dtype=gc.w_up.dtype)
            mask[:V, :] = 0.0
            mask[self.lanes, :] = 0.0
            if self.gpn == 2:
                # Rising gates ONLY on inputs (cols N..N+V-1) and recall lanes (cols N+lanes) — exp6 pitfall 2!
                mask[:, N:N + V] = 0.0
                mask[:, N + self.lanes] = 0.0
            gc.mask_up = mask
            gc.mask_dn = mask.clone()

            # Capacitance & leak/bias setup matching CircuitLM + CircuitNet
            gc.c[:V] = -8.0
            gc.w_leak[:V] = _logit(0.9)
            gc.bias_on[:V] = 0.0
            gc.c[self.lanes] = -8.0
            gc.w_leak[self.lanes] = _logit(0.9)
            gc.bias_on[self.lanes] = 0.0
            # Inner & output capacitances: CircuitLM default (c = -4 + N(0,1), 15% slow)
            c_rest = -4.0 + torch.randn(N, generator=g, device=dev, dtype=torch.float64)
            n_slow = int(0.15 * N)
            c_rest[:n_slow] = 1.5 * torch.randn(n_slow, generator=g, device=dev, dtype=torch.float64)
            gc.c[V:] = c_rest[V:]
            gc.c[self.lanes] = -8.0

            if self.gpn == 2:
                # exp6 CMOS gate init: rising bank [0..N-1], falling bank [N..2N-1]
                r1 = torch.rand(N, generator=g, device=dev, dtype=torch.float64)
                r2 = torch.rand(N, generator=g, device=dev, dtype=torch.float64)
                r3 = torch.rand(N, generator=g, device=dev, dtype=torch.float64)
                r4 = torch.rand(N, generator=g, device=dev, dtype=torch.float64)
                ap, tp = 6.0 + 6.0 * r1, 0.45 + 0.33 * r2
                an_, tn_ = -(6.0 + 6.0 * r3), 0.22 + 0.33 * r4
                gc.a[:N].copy_(ap); gc.b[:N].copy_(-ap * tp)
                gc.a[N:].copy_(an_); gc.b[N:].copy_(-an_ * tn_)
                # Rising-only sharp identity gates on inputs & lanes
                gc.a[:V] = 12.0; gc.b[:V] = -6.0
                gc.a[self.lanes] = 12.0; gc.b[self.lanes] = -6.0
                # Re-scale link weights for actual fan-in
                fan_in = mask.sum(dim=1).clamp_min(1.0)
                tp_w = (1.0 / (0.3 * fan_in)).clamp(1e-5, 0.5)
                rmean = torch.log(tp_w / (1.0 - tp_w)).unsqueeze(1)
                for w in (gc.w_up, gc.w_dn):
                    w.copy_(rmean + torch.randn(N, D, generator=g, device=dev, dtype=w.dtype))
                    w[:, :V] = _logit(0.3) + torch.randn(N, V, generator=g, device=dev, dtype=w.dtype)
                    w[:, self.lanes] = _logit(rm.LANE_DRIVE) + torch.randn(N, nn_, generator=g, device=dev, dtype=w.dtype)
            else:
                # 1-gate: exact CircuitLM + remember.CircuitNet init
                gc.a[:V] = 12.0; gc.b[:V] = -6.0
                gc.a[self.lanes] = 12.0; gc.b[self.lanes] = -6.0
                for w in (gc.w_up, gc.w_dn):
                    w[:, :V] = _logit(0.3) + torch.randn(N, V, generator=g, device=dev, dtype=w.dtype)
                    w[:, self.lanes] = _logit(rm.LANE_DRIVE) + torch.randn(N, nn_, generator=g, device=dev, dtype=w.dtype)

        # Rest voltage pattern: 0 on inputs & recall lanes, 0.5 elsewhere
        rest = torch.full((1, N), 0.5, device=dev)
        rest[:, :V] = 0.0
        rest[:, self.lanes] = 0.0
        self.register_buffer("rest", rest)

    def active_trainable_count(self):
        gc = self.gc
        n_links = 2 * int(gc.mask_up.sum().item())
        # Per-node params: a, b, c, w_bias, w_leak + switches + 6 scalars
        n_gates = 2 * (self.gpn * self.N - (self.V + rm.N_NOTE if self.gpn == 2 else 0))
        n_node = 3 * self.N
        n_sw = (2 * len(self.sw_nodes)) if self.has_switch else 0
        return n_links + n_gates + n_node + n_sw + 6

    def raw_trainable_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def physical(self, state_dtype=torch.float32):
        return self.gc.physical(state_dtype=state_dtype)

    def k_in(self):
        return (K_MAX * torch.sigmoid(self.in_gain)).float()

    def start(self, B, ring=rm.NOTES):
        v = self.rest.expand(B, -1).contiguous()
        dev = v.device
        return dict(
            v=v,
            keys=torch.zeros(B, ring, rm.N_NOTE, device=dev),
            vals=torch.zeros(B, ring, rm.N_NOTE, device=dev),
            valid=torch.zeros(B, ring, dtype=torch.bool, device=dev),
            pos=torch.zeros(B, dtype=torch.long, device=dev),
            nxt=torch.full((B, ring), -1, dtype=torch.long, device=dev),
            copy=torch.zeros(B, self.V, device=dev),
        )

    def _one_pass(self, v_gate, v_state, I, dt, P, record=False):
        """Exact conductance step with optional per-node speed switch sigma_i scaling up, dn, and I together."""
        # Gate signals from v_gate (supports gpn=1 or gpn=2)
        if self.gpn == 1:
            s = torch.sigmoid(P.b + P.a * v_gate)
        else:
            s = torch.sigmoid(P.b + P.a * v_gate.repeat(1, 2))
        if P.W.dtype == v_gate.dtype:
            G = s @ P.W.T + P.g0
        else:
            G = (s.to(P.W.dtype) @ P.W.T).to(v_gate.dtype) + P.g0
        up = G[:, :self.N]
        dn = G[:, self.N:]
        if self.has_switch:
            if self.sw_override is not None:
                sig = torch.full((v_gate.shape[0], len(self.sw_nodes)), float(self.sw_override),
                                 dtype=v_gate.dtype, device=v_gate.device)
            else:
                sa = self.sw_a.to(v_gate.dtype)
                sb = self.sw_b.to(v_gate.dtype)
                sig = torch.sigmoid(sb + sa * v_gate[:, self.sw_ctrl])
            if record and self.sw_trace is not None:
                self.sw_trace.append(sig.detach())
            mult = torch.ones_like(v_state)
            mult = mult.scatter(1, self.sw_nodes[None, :].expand(v_state.shape[0], -1), sig)
            up = up * mult
            dn = dn * mult
            I_eff = I * mult
        else:
            I_eff = I
        tot = up + dn
        safe_tot = tot.clamp_min(_TINY)
        v_inf = (up * V_S + I_eff) / safe_tot
        # When tot == 0 (switch completely shut), expm1(0) = 0 -> v_new == v_state exactly!
        return v_state - torch.expm1(tot * (P.neg_inv_C * dt)) * (v_inf - v_state)

    def _step(self, v, I, dt, P):
        """Exact midpoint step matching GateCircuit.step() (predictor full-step + lerp 0.5 midpoint)."""
        v1 = self._one_pass(v, v, I, dt, P, record=False)
        v_mid = 0.5 * (v + v1)
        return self._one_pass(v_mid, v, I, dt, P, record=True)

    def _run(self, v, I, S, dt, P):
        for _ in range(S):
            v = self._step(v, I, dt, P)
        return v

    def char(self, st, ch, S, dt, P, ckpt=False):
        v = st["v"]
        B = v.shape[0]
        sil = ch < 0
        I = F.one_hot(ch.clamp(min=0), self.N).to(v.dtype) * (self.k_in() * (~sil).to(v.dtype))[:, None]
        new = dict(st)
        lane_k = (K_MAX * torch.sigmoid(self.lane_gain)).float()
        rec = rm.attend(v[:, self.qry], st["keys"], st["vals"], st["valid"], self.log_sharp.exp().float())
        I = I.index_add(1, self.lanes, rec * lane_k)
        ring = st["keys"].shape[1]
        last = ((st["pos"] - 1) % ring)[:, None]
        fill = ~sil & (st["pos"] > 0) & (st["nxt"].gather(1, last)[:, 0] < 0)
        new["nxt"] = torch.where(fill[:, None], st["nxt"].scatter(1, last, ch.clamp(min=0)[:, None]), st["nxt"])
        if ckpt:
            v = checkpoint(lambda a, b: self._run(a, b, S, dt, P), v, I, use_reentrant=False)
        else:
            v = self._run(v, I, S, dt, P)
        new["v"] = v
        w = ~sil
        idx = (st["pos"] % ring)[:, None, None].expand(B, 1, rm.N_NOTE)
        keys = st["keys"].scatter(1, idx, rm.q8(v[:, self.key])[:, None])
        vals = st["vals"].scatter(1, idx, rm.q8(v[:, self.val])[:, None])
        valid = st["valid"].scatter(1, idx[:, :, 0], torch.ones_like(idx[:, :, 0], dtype=torch.bool))
        new.update(keys=torch.where(w[:, None, None], keys, st["keys"]),
                   vals=torch.where(w[:, None, None], vals, st["vals"]),
                   valid=torch.where(w[:, None], valid, st["valid"]),
                   pos=st["pos"] + w.long())
        nxt = new["nxt"].scatter(1, idx[:, :, 0], torch.full_like(idx[:, :, 0], -1))
        new["nxt"] = torch.where(w[:, None], nxt, new["nxt"])
        new["copy"] = rm.copy_read(v[:, self.cqry], new["keys"], new["valid"], new["nxt"],
                                   self.log_sharp_copy.exp().float(), self.V)
        return new

    def logits(self, st):
        out = st["v"][:, -self.V:] + (K_MAX * torch.sigmoid(self.copy_gain)).float() * st["copy"]
        return self.beta.float() * out

    def seq_loss(self, x, y, m, S, dt, ckpt=True, want_logits=False):
        P = self.physical()
        st = self.start(x.shape[0], ring=min(x.shape[1], rm.NOTES))
        total, lgs = 0.0, []
        for t in range(x.shape[1]):
            st = self.char(st, x[:, t], S, dt, P, ckpt)
            lg = self.logits(st)
            if want_logits:
                lgs.append(lg.detach())
            total = total + (F.cross_entropy(lg, y[:, t], reduction="none") * m[:, t]).sum()
        bits = total / (m.sum() * rm.LN2)
        return (bits, torch.stack(lgs, 1)) if want_logits else bits


# ------------------------------------------------------------------------------------ selftest
def selftest(dev):
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    rm.set_data("converse")
    vocab = rm.vocab_of_text()
    V = vocab.size

    # 1. With every switch fixed at 1.0, ES's step equals GateCircuit's step to 1e-12 (64-bit)
    net_es = RematchCircuit("ES", V, seed=1, dev="cpu", n_nodes=256)
    with torch.no_grad():
        net_es.sw_override = 1.0
        P64 = net_es.physical(state_dtype=torch.float64)
        v0 = torch.rand(4, 256, dtype=torch.float64)
        I0 = torch.zeros_like(v0)
        I0[:, 3] = 0.7
        v_es = net_es._step(v0, I0, 0.005, P64)
        v_gc = net_es.gc.step(v0, I0, 0.005, P64)
        d1 = float((v_es - v_gc).abs().max())
        net_es.sw_override = None
    check("ES with switch=1 equals GateCircuit.step to 1e-12 (64-bit)", d1 < 1e-12, f"(diff {d1:.2e})")

    # 2. With falling bank masked off, E2's step equals 1-gate circuit with same weights
    net_e2 = RematchCircuit("E2", V, seed=2, dev="cpu", n_nodes=256)
    with torch.no_grad():
        net_e2.gc.mask_up[:, 256:] = 0.0
        net_e2.gc.mask_dn[:, 256:] = 0.0
        P_e2 = net_e2.physical(state_dtype=torch.float64)
        # Build 1-gate reference with exact same rising params
        ref1 = GateCircuit.dense(256, gates_per_node=1, cap_min=0.002, cap_max=0.5, seed=2)
        ref1.w_up.copy_(net_e2.gc.w_up[:, :256])
        ref1.w_dn.copy_(net_e2.gc.w_dn[:, :256])
        ref1.mask_up = net_e2.gc.mask_up[:, :256].clone()
        ref1.mask_dn = net_e2.gc.mask_dn[:, :256].clone()
        ref1.a.copy_(net_e2.gc.a[:256])
        ref1.b.copy_(net_e2.gc.b[:256])
        ref1.c.copy_(net_e2.gc.c)
        ref1.w_bias.copy_(net_e2.gc.w_bias)
        ref1.w_leak.copy_(net_e2.gc.w_leak)
        ref1.bias_on.copy_(net_e2.gc.bias_on)
        P_r1 = ref1.physical(state_dtype=torch.float64)
        v0 = torch.rand(4, 256, dtype=torch.float64)
        I0 = torch.zeros_like(v0)
        I0[:, 5] = 0.8
        d2 = float((net_e2._step(v0, I0, 0.005, P_e2) - ref1.step(v0, I0, 0.005, P_r1)).abs().max())
    check("E2 with falling bank masked equals 1-gate circuit with same weights", d2 < 1e-12, f"(diff {d2:.2e})")

    # 3. Node with switch=0 keeps its voltage exactly over 60 s
    with torch.no_grad():
        net_es.sw_override = 0.0
        v0 = torch.rand(4, 256, dtype=torch.float64)
        v = v0.clone()
        I0 = torch.zeros_like(v0)
        I0[:, 0] = 1.0
        for _ in range(12):                          # 12 steps of 5 s = 60 s
            v = net_es._step(v, I0, 5.0, P64)
        d3 = float((v[:, net_es.sw_nodes] - v0[:, net_es.sw_nodes]).abs().max())
        net_es.sw_override = None
    check("switch=0 holds switched node voltages exactly over 60 s", d3 == 0.0, f"(max drift {d3:.2e})")

    # 4. Fixed sigma: target voltage unchanged, time constant divided by sigma
    with torch.no_grad():
        net_es.gc.a.zero_()                          # fix gates for exact closed-form check
        P64f = net_es.physical(state_dtype=torch.float64)
        v0 = torch.rand(4, 256, dtype=torch.float64)
        I0 = torch.zeros_like(v0)
        net_es.sw_override = 1.0
        v_sig1_dt = net_es._one_pass(v0, v0, I0, 0.01, P64f)
        net_es.sw_override = 0.25
        v_sig025_4dt = net_es._one_pass(v0, v0, I0, 0.04, P64f)
        d4 = float((v_sig1_dt[:, net_es.sw_nodes] - v_sig025_4dt[:, net_es.sw_nodes]).abs().max())
        net_es.sw_override = None
    check("fixed sigma=0.25 over 4*dt equals sigma=1 over dt (same target, tau/sigma)", d4 < 1e-14, f"(diff {d4:.2e})")

    # 5. Active trainable count of E2, ES, E2S within 2% of E's active trainable (1,905,574)
    e_active = 1_905_574
    for arm in ("E2", "ES", "E2S"):
        m = RematchCircuit(arm, V, seed=1, dev="cpu")
        na, nr = m.active_trainable_count(), m.raw_trainable_count()
        rel = abs(na - e_active) / e_active
        check(f"{arm} active trainable within 2% of E ({e_active:,})", rel < 0.02,
              f"(N={m.N}, active={na:,}, raw={nr:,}, rel={100*rel:.2f}%)")

    # 6. Replay CUDA graph compatibility & timing on GPU
    if dev == "cuda":
        for arm in ("E2", "ES", "E2S"):
            m = RematchCircuit(arm, V, seed=1, dev=dev)
            rp = rm.Replay(m)
            x = torch.randint(0, V, (128, 128), device=dev)
            y = torch.randint(0, V, (128, 128), device=dev)
            msk = torch.ones(128, 128, device=dev)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            rp.zero()
            b = rp.run(x, y, msk, 2, 1.0)
            torch.cuda.synchronize()
            dt_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            rp.zero()
            b2 = rp.run(x, y, msk, 2, 1.0)
            torch.cuda.synchronize()
            dt_r = time.perf_counter() - t1
            peak = torch.cuda.max_memory_allocated() / 2**30
            check(f"{arm} Replay CUDA graph runs cleanly", torch.isfinite(b2),
                  f"(replay {dt_r:.2f}s for 128x128 S=2, peak {peak:.2f} GB)")
            del m, rp
            torch.cuda.empty_cache()

    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------ train & eval (E's exact recipe)
def ckpt_path(arm, stage, seed):
    return WORK / f"rematch_{stage}_{arm}_s{seed}.pt"


def train_and_eval(arm, seed, dev, init_sw_open=0.95):
    import layered as ly  # reuse exact remember.py eval_stage!
    rm.set_data("turns")
    vocab = rm.vocab_of_text()
    V = vocab.size
    NL, _ = rm.vocab_ids(vocab)
    net = RematchCircuit(arm, V, seed, dev, init_sw_open=init_sw_open)
    rp = rm.Replay(net) if dev == "cuda" else None
    n_act, n_raw = net.active_trainable_count(), net.raw_trainable_count()
    print(f"rematch {arm} s{seed}: N={net.N}, gpn={net.gpn}, switch={net.has_switch}, "
          f"active={n_act:,} raw={n_raw:,}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    stage_stats = {}
    for stage, data_name, passes, lr0 in (
        ("turns", "turns", 10.0, 0.02),
        ("turns12", "turns12", 2.0, 0.005),
    ):
        rm.set_data(data_name)
        tr, held = rm.records(vocab)
        mt, mh = rm.TURNS_SHAPE[data_name]
        runs = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
        batch = 128
        per_pass = len(tr) // batch
        planned = int(round(passes * per_pass))
        steps = (2, 4)
        pick = np.random.default_rng(seed).integers(0, len(steps), planned + 1)
        opt = torch.optim.Adam(net.parameters(), lr=lr0)
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        recent, log, history = [], [], []
        print(f"\n=== {arm} Stage {stage}: {planned} upd, lr {lr0} ===", flush=True)
        for u in range(planned):
            x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs.batch(seed, u, batch), None, NL, False))
            S = steps[int(pick[u])]
            for grp in opt.param_groups:
                grp["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, u / max(1, planned)))))
            rp.zero()
            bits = rp.run(x, y, m, S, 1.0)
            if torch.isfinite(bits):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                recent.append(float(bits.detach()))
            else:
                rp.zero()
            if (u + 1) % 50 == 0 or u + 1 == planned:
                b_m = round(float(np.mean(recent)), 4) if recent else 0.0
                log.append(dict(update=u + 1, train_bits=b_m))
                sec = time.perf_counter() - t0
                print(f"  {time.strftime('%H:%M:%S')} {arm} {stage} upd {u + 1:4d}/{planned} train={b_m:.3f} bpc "
                      f"{sec / (u + 1):.2f} s/upd {sec / 60:5.1f} min", flush=True)
                recent = []
            if (u + 1) in (planned // 2, planned):
                hb = ly.held_bits_chunked(net, held, dev, NL, chunk=32)
                history.append(dict(update=u + 1, held_out_bits=round(hb, 4)))
                print(f"    held out: {hb:.4f} bits/char", flush=True)
        secs = round(time.perf_counter() - t0, 1)
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0.0
        WORK.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=net.state_dict(), arm=arm, seed=seed, stage=stage, N=net.N,
                        history=history, seconds=secs, peak_GB=peak), ckpt_path(arm, stage, seed))
        # Evaluate + measure switch openness during talking and silence
        net.eval()
        ev = ly.eval_stage(net, vocab, dev, seed)
        sw_info = None
        if net.has_switch:
            with torch.no_grad():
                st_sw = rm.Stepper(net, 16, dev)
                net.sw_trace = []
                rm.feed_question(st_sw, vocab, ["What does a cat eat?"] * 16, dev, 0)
                talk_vals = torch.cat([t.reshape(-1) for t in net.sw_trace])
                net.sw_trace = []
                st_sw.silence(50)
                sil_vals = torch.cat([t.reshape(-1) for t in net.sw_trace])
                net.sw_trace = None
                sw_info = dict(
                    talk_mean=round(float(talk_vals.mean()), 4), talk_median=round(float(talk_vals.median()), 4),
                    talk_p10=round(float(talk_vals.quantile(0.1)), 4), talk_p90=round(float(talk_vals.quantile(0.9)), 4),
                    sil_mean=round(float(sil_vals.mean()), 4), sil_median=round(float(sil_vals.median()), 4),
                    sil_p10=round(float(sil_vals.quantile(0.1)), 4), sil_p90=round(float(sil_vals.quantile(0.9)), 4),
                )
        net.train()
        stage_stats[stage] = dict(updates=planned, seconds=secs, sec_per_update=round(secs / planned, 3),
                                  peak_GB=peak, history=history, eval=ev, switches=sw_info,
                                  final_train_bits=log[-1]["train_bits"] if log else None)
        print(f"  [{arm} {stage} EVAL] M1={ev['M1']}% M2={ev['M2']}% C1={ev['C1']}% T1={ev['T1']}% "
              f"S2={ev['S2_in']}/{ev['S2_fresh']} ({ev['S2_ratio']}%) loops={ev['loops']}% sw={sw_info}", flush=True)
        (OUT / f"rematch_{arm}_s{seed}.json").write_text(json.dumps(dict(
            arm=arm, seed=seed, N=net.N, gpn=net.gpn, has_switch=net.has_switch,
            active_trainable=n_act, raw_trainable=n_raw, stages=stage_stats), indent=1), encoding="utf-8")
    print("DONE\nexit=0", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "all"))
    ap.add_argument("--arm", default="E2", choices=("E2", "ES", "E2S"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init-sw-open", type=float, default=0.95)
    ap.add_argument("--gpu-mem-gb", type=float, default=2.5)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.gpu_mem_gb and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, o.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    if o.cmd == "selftest":
        sys.exit(selftest(dev))
    sys.exit(train_and_eval(o.arm, o.seed, dev, init_sw_open=o.init_sw_open))


if __name__ == "__main__":
    main()
