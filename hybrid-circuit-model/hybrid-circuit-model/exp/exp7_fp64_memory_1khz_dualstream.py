"""Experiment B (exp7): Unique Circuit Physics Runtime Verification.

Closes all remaining low-level physics guardrails from the design spec:
  - Test 7A: Dedicated fp64 vs fp32 vs bf16 High-Z Slow Held-State Memory Organ
             (60 s and 10 min holding drift + slow-accumulation rounding underflow + fp64 latency cost).
  - Test 7B: True Concurrent Dual CUDA Streams (High-Priority Stream 1 pacing real wall-clock 30 Hz
             frames on the FULL 5,120-node Parallel Core + Living Shell while Stream 2 runs async
             exact-ODE micro-BPTT in the idle gaps -> measures p50/p95/p99 latency & dropped frames!).
  - Test 7C: Multi-Rate 1 kHz Fast Wire/Audio Organ (dt = 1.0 ms, 33 substeps/frame) decoding raw
             1-wire continuous sine tones (zero FFT!) & driving PWM waveforms, bridged via gated-rail
             bus to a 30 Hz cortex.

Writes full structured report to runs/exp7_physics_runtime.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from exp.living_assistant_arch import AssistantConfig, LivingHybridAssistant, _organ_pass  # noqa: E402
from model.circuit import G_MAX, V_S  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

_TINY = 1e-30
OUT_PATH = ROOT / "runs" / "exp7_physics_runtime.json"


# ---------------------------------------------------------------------------
# Test 7A: Dedicated fp64 vs fp32 vs bf16 High-Z Slow Held-State Memory Organ
# ---------------------------------------------------------------------------
def run_test_7a_fp64_memory(device: str) -> dict:
    print("\n=== TEST 7A: Dedicated fp64 vs fp32 vs bf16 High-Z Slow Memory Organ ===", flush=True)
    N = 512
    g = torch.Generator(device=device).manual_seed(42)

    # High-Z isolated memory capacitors: C in [1.0, 5.0] s, tiny residual leak g_tot ~ 1e-4
    C64 = torch.exp(math.log(1.0) + torch.rand(N, generator=g, device=device, dtype=torch.float64) * math.log(5.0))
    # Sparse gated self-latching weights (very small leak when off, strong latch)
    Wu64 = (1e-4 * torch.rand(N, N, generator=g, device=device, dtype=torch.float64)) / N
    Wd64 = (1e-4 * torch.rand(N, N, generator=g, device=device, dtype=torch.float64)) / N
    a64 = 8.0 * (torch.rand(N, generator=g, device=device, dtype=torch.float64) - 0.5)
    b64 = -a64 * 0.5
    up0_64 = torch.full((N,), 5e-6, device=device, dtype=torch.float64)
    dn0_64 = torch.full((N,), 5e-6, device=device, dtype=torch.float64)
    negC64 = -1.0 / C64

    # 1. Exact long-horizon holding + tiny-current slow accumulation test:
    #    Half the nodes hold static analog voltages (I = 0);
    #    Half receive a tiny slow drift/evidence current I = +2e-4 (tests precision underflow!).
    v0_64 = (0.15 + 0.70 * torch.rand(1, N, generator=g, device=device, dtype=torch.float64))
    I_tiny_64 = torch.zeros(1, N, device=device, dtype=torch.float64)
    I_tiny_64[:, N // 2:] = 2.0e-4  # accumulates ~ +0.024 V over 60s on a 0.5s-5s cap (tiny ~1e-5 V/step!)

    dt = 1.0 / 30.0  # 30 Hz live step

    def run_horizon(dtype: torch.dtype, n_steps: int):
        v = v0_64.to(dtype).clone()
        I = I_tiny_64.to(dtype)
        Wu, Wd = Wu64.to(dtype), Wd64.to(dtype)
        a, b = a64.to(dtype), b64.to(dtype)
        up0, dn0 = up0_64.to(dtype), dn0_64.to(dtype)
        negC = negC64.to(dtype)

        def one_pass(vg, v_in, k_dt):
            s = torch.sigmoid(torch.addcmul(b, a, vg))
            up = s @ Wu.T + up0
            dn = s @ Wd.T + dn0
            tot = (up + dn).clamp_min(1e-30 if dtype == torch.float64 else 1e-20)
            drive = up + I
            return torch.addcmul(v_in, torch.expm1(tot * (negC * k_dt)), drive / tot - v_in, value=-1.0)

        with torch.no_grad():
            for _ in range(n_steps):
                vm = one_pass(v, v, 0.5 * dt)
                v = one_pass(vm, v, dt)
        return v.to(torch.float64)

    # 60 seconds (1,800 steps) and 10 minutes (18,000 steps)
    res_60s_64 = run_horizon(torch.float64, 1800)
    res_60s_32 = run_horizon(torch.float32, 1800)
    res_60s_bf = run_horizon(torch.bfloat16, 1800)

    res_10m_64 = run_horizon(torch.float64, 18000)
    res_10m_32 = run_horizon(torch.float32, 18000)
    res_10m_bf = run_horizon(torch.bfloat16, 18000)

    # Measure tiny-current integration fidelity (true delta over 60s vs measured)
    true_delta_60s = (res_60s_64[:, N // 2:] - v0_64[:, N // 2:]).abs().mean().item()
    bf16_delta_60s = (res_60s_bf[:, N // 2:] - v0_64[:, N // 2:]).abs().mean().item()
    fp32_delta_60s = (res_60s_32[:, N // 2:] - v0_64[:, N // 2:]).abs().mean().item()

    err_60s_fp32 = (res_60s_32 - res_60s_64).abs().max().item()
    err_60s_bf16 = (res_60s_bf - res_60s_64).abs().max().item()
    err_10m_fp32 = (res_10m_32 - res_10m_64).abs().max().item()
    err_10m_bf16 = (res_10m_bf - res_10m_64).abs().max().item()
    hold_drift_60s_fp64 = (res_60s_64[:, :N // 2] - v0_64[:, :N // 2]).abs().max().item()

    # Latency benchmark: 1 live 30 Hz step of a 512-node fp64 High-Z Memory Organ on GPU!
    v_bench = v0_64.clone()
    I_bench = I_tiny_64.clone()
    with torch.no_grad():
        for _ in range(20):
            s = torch.sigmoid(torch.addcmul(b64, a64, v_bench))
            up = s @ Wu64.T + up0_64
            dn = s @ Wd64.T + dn0_64
            tot = (up + dn).clamp_min(_TINY)
            v_bench = torch.addcmul(v_bench, torch.expm1(tot * (negC64 * dt)), (up + I_bench) / tot - v_bench, value=-1.0)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            # 2-pass midpoint exact step
            s1 = torch.sigmoid(torch.addcmul(b64, a64, v_bench))
            up1 = s1 @ Wu64.T + up0_64
            dn1 = s1 @ Wd64.T + dn0_64
            tot1 = (up1 + dn1).clamp_min(_TINY)
            vm = torch.addcmul(v_bench, torch.expm1(tot1 * (negC64 * 0.5 * dt)), (up1 + I_bench) / tot1 - v_bench, value=-1.0)
            s2 = torch.sigmoid(torch.addcmul(b64, a64, vm))
            up2 = s2 @ Wu64.T + up0_64
            dn2 = s2 @ Wd64.T + dn0_64
            tot2 = (up2 + dn2).clamp_min(_TINY)
            v_bench = torch.addcmul(v_bench, torch.expm1(tot2 * (negC64 * dt)), (up2 + I_bench) / tot2 - v_bench, value=-1.0)
        if device == "cuda":
            torch.cuda.synchronize()
        fp64_step_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

    out = dict(
        nodes=N,
        hold_drift_60s_fp64_V=hold_drift_60s_fp64,
        max_err_60s_fp32_vs_fp64_V=err_60s_fp32,
        max_err_60s_bf16_vs_fp64_V=err_60s_bf16,
        max_err_10m_fp32_vs_fp64_V=err_10m_fp32,
        max_err_10m_bf16_vs_fp64_V=err_10m_bf16,
        tiny_current_true_delta_60s_V=true_delta_60s,
        tiny_current_fp32_delta_60s_V=fp32_delta_60s,
        tiny_current_bf16_delta_60s_V=bf16_delta_60s,
        bf16_stagnation_pct_error=abs(bf16_delta_60s - true_delta_60s) / max(true_delta_60s, 1e-9) * 100.0,
        fp64_512node_step_ms=fp64_step_ms,
        pct_of_30hz_frame=fp64_step_ms / 33.33 * 100.0,
        passed=bool(fp64_step_ms < 1.0 and hold_drift_60s_fp64 < 0.005 and err_10m_fp32 < err_10m_bf16),
    )
    print(f"  60s High-Z hold drift (fp64): {hold_drift_60s_fp64:.6f} V | "
          f"60s err vs fp64: fp32={err_60s_fp32:.2e} V, bf16={err_60s_bf16:.2e} V", flush=True)
    print(f"  10m err vs fp64: fp32={err_10m_fp32:.2e} V, bf16={err_10m_bf16:.2e} V | "
          f"tiny-I bf16 stagnation error: {out['bf16_stagnation_pct_error']:.1f}%", flush=True)
    print(f"  512-node fp64 High-Z organ 30 Hz step: {fp64_step_ms:.3f} ms ({out['pct_of_30hz_frame']:.2f}% of frame)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Test 7B: True Concurrent Dual CUDA Streams (30 Hz Live + Async Micro-BPTT)
# ---------------------------------------------------------------------------
def run_test_7b_dual_cuda_streams(device: str) -> dict:
    print("\n=== TEST 7B: True Concurrent Dual CUDA Streams (5,120-Node Core @ 30 Hz + Async Micro-BPTT) ===", flush=True)
    cfg = AssistantConfig(n_fast_core=2560, n_slow_core=2560, core_bus_width=512, gemm_dtype="bfloat16")
    bot = LivingHybridAssistant(cfg, seed=42, device=device)
    bot.freeze_core()
    h0 = bot.core_hash()
    k_rec = bot.recruit_next_dormant(init_alpha=0.10)
    assert k_rec == 0
    stem0_params = (list(bot.stem_organs[0].parameters()) +
                    [bot.stem_in_up[0], bot.stem_in_dn[0], bot.stem_out_up[0], bot.stem_out_dn[0],
                     bot.stem_shunt_w[0], bot.stem_ctx_w[0], bot.stem_ctx_b[0], bot.stem_alpha[0]])
    opt = torch.optim.Adam(stem0_params, lr=0.015)

    # Pre-materialize Frozen Core physical ONCE (Core is bit-exact frozen!)
    P_core = bot.core.physical(state_dtype=torch.float32)

    # Create TWO real CUDA streams: high-priority live 30 Hz stream + background learning stream!
    stream_live = torch.cuda.Stream(device=device, priority=-1)
    stream_learn = torch.cuda.Stream(device=device, priority=0)

    # Prepare frozen-core cached replay batch for Stream 2 micro-BPTT (B=16, T=16 steps)
    B_rep, T_rep = 16, 16
    ls = math.log(cfg.cap_max / cfg.cap_min)
    rep_s_bus = torch.rand(B_rep, T_rep, bot.bus_tap, device=device) * 0.6
    rep_tgt = torch.tanh(rep_s_bus[:, :, :2] - 0.3)

    def run_bg_micro_bptt_step():
        """Runs exact-ODE micro-BPTT on Stem Organ #0 + Shell on CUDA Stream 2 (cached Physical)!"""
        opt.zero_grad(set_to_none=True)
        v_st = torch.full((B_rep, cfg.n_stem), 0.5, device=device)
        v_sh = torch.full((B_rep, cfg.n_shell), 0.5, device=device)
        org = bot.stem_organs[0]
        negC_st = -1.0 / (cfg.cap_min * torch.exp(torch.sigmoid(org["c"]) * ls))
        Wu_st, Wd_st = G_MAX * torch.sigmoid(org["w_up"]), G_MAX * torch.sigmoid(org["w_dn"])
        up0_st, dn0_st = G_MAX * torch.sigmoid(org["w_bias"]), G_MAX * torch.sigmoid(org["w_leak"])
        InU_st, InD_st = G_MAX * torch.sigmoid(bot.stem_in_up[0]), G_MAX * torch.sigmoid(bot.stem_in_dn[0])
        OutU_st, OutD_st = G_MAX * torch.sigmoid(bot.stem_out_up[0]), G_MAX * torch.sigmoid(bot.stem_out_dn[0])
        ShW_st = torch.sigmoid(bot.stem_shunt_w[0])

        sh = bot.shell
        negC_sh = -1.0 / (cfg.cap_min * torch.exp(torch.sigmoid(sh["c"]) * ls))
        Wu_sh, Wd_sh = G_MAX * torch.sigmoid(sh["w_up"]), G_MAX * torch.sigmoid(sh["w_dn"])
        up0_sh, dn0_sh = G_MAX * torch.sigmoid(sh["w_bias"]), G_MAX * torch.sigmoid(sh["w_leak"])
        C2Su, C2Sd = G_MAX * torch.sigmoid(bot.core_to_shell_up), G_MAX * torch.sigmoid(bot.core_to_shell_dn)

        loss = 0.0
        dt_step = 1.0 / 30.0
        for t in range(T_rep):
            sb = rep_s_bus[:, t]
            v_st, sk, _ = _organ_pass(v_st, v_st, org["a"], org["b"], Wu_st, Wd_st, up0_st, dn0_st,
                                      negC_st, None, dt_step, extra_up=sb @ InU_st.T, extra_dn=sb @ InD_st.T)
            g_ctx = torch.sigmoid(sb @ bot.stem_ctx_w[0] + bot.stem_ctx_b[0]).unsqueeze(-1)
            eff = torch.clamp_min(bot.stem_alpha[0], 0.0) * g_ctx
            m_sh = torch.sigmoid(bot.shunt_base - eff * (sk @ ShW_st.T))
            bus_u = (sb * m_sh) @ C2Su.T + eff * (sk @ OutU_st.T)
            bus_d = (sb * m_sh) @ C2Sd.T + eff * (sk @ OutD_st.T)
            v_sh, _, _ = _organ_pass(v_sh, v_sh, sh["a"], sh["b"], Wu_sh, Wd_sh, up0_sh, dn0_sh,
                                     negC_sh, None, dt_step, extra_up=bus_u, extra_dn=bus_d)
            motor = torch.stack([2.0 * (v_sh[:, 0] - v_sh[:, 1]), 2.0 * (v_sh[:, 2] - v_sh[:, 3])], dim=-1)
            loss = loss + F.mse_loss(motor, rep_tgt[:, t])
        (loss / T_rep).backward()
        torch.nn.utils.clip_grad_norm_(stem0_params, 1.0)
        opt.step()

    # Warm up both streams
    st_live = bot.rest_state(1)
    cid = torch.tensor([5], device=device)
    for _ in range(5):
        with torch.cuda.stream(stream_live):
            with torch.no_grad():
                st_live, _, _, _ = bot.step_live(st_live, cid, dt=0.01, P_core=P_core)
    with torch.cuda.stream(stream_learn):
        run_bg_micro_bptt_step()
    torch.cuda.synchronize()

    # Run REAL wall-clock 30 Hz live loop on Main Thread (CUDA Stream 1) while a dedicated
    # Background Thread runs continuous async exact-ODE micro-BPTT on CUDA Stream 2!
    import threading
    n_frames = 150
    frame_period = 1.0 / 30.0  # 33.333 ms
    live_exec_ms = []
    dropped_frames = 0
    bg_updates_completed = 0
    stop_bg = threading.Event()
    bg_lock = threading.Lock()

    def bg_worker():
        nonlocal bg_updates_completed
        while not stop_bg.is_set():
            with torch.cuda.stream(stream_learn):
                run_bg_micro_bptt_step()
            stream_learn.synchronize()
            with bg_lock:
                bg_updates_completed += 1
            time.sleep(0.002)  # yield GIL cleanly to high-priority 30 Hz thread

    worker = threading.Thread(target=bg_worker, daemon=True)
    worker.start()

    t_start = time.perf_counter()
    for f in range(n_frames):
        target_t = t_start + f * frame_period
        now = time.perf_counter()
        if now < target_t:
            time.sleep(target_t - now)

        # High-priority Stream 1: execute live 30 Hz frame!
        f_t0 = time.perf_counter()
        with torch.cuda.stream(stream_live):
            with torch.no_grad():
                st_live, _, _, _ = bot.step_live(st_live, cid, dt=0.01, P_core=P_core)
        stream_live.synchronize()
        exec_ms = (time.perf_counter() - f_t0) * 1000.0
        live_exec_ms.append(exec_ms)

        if time.perf_counter() > (target_t + frame_period):
            dropped_frames += 1

    stop_bg.set()
    worker.join(timeout=2.0)
    torch.cuda.synchronize()

    arr = np.array(live_exec_ms)
    out = dict(
        n_frames=n_frames,
        target_frame_ms=33.333,
        live_exec_p50_ms=float(np.quantile(arr, 0.50)),
        live_exec_p95_ms=float(np.quantile(arr, 0.95)),
        live_exec_p99_ms=float(np.quantile(arr, 0.99)),
        live_exec_max_ms=float(arr.max()),
        dropped_frames=int(dropped_frames),
        bg_micro_bptt_updates_in_5s=int(bg_updates_completed),
        bg_updates_per_second=float(bg_updates_completed / 5.0),
        core_hash_preserved=bool(bot.core_hash() == h0),
        passed=bool(dropped_frames == 0 and np.quantile(arr, 0.99) < 15.0 and bg_updates_completed >= 5),
    )
    print(f"  150 live 30Hz frames (5.0s): p50={out['live_exec_p50_ms']:.2f} ms, p95={out['live_exec_p95_ms']:.2f} ms, "
          f"p99={out['live_exec_p99_ms']:.2f} ms, max={out['live_exec_max_ms']:.2f} ms | "
          f"dropped={dropped_frames} | async Stream-2 BPTT updates={bg_updates_completed} ({out['bg_updates_per_second']:.1f}/s)",
          flush=True)
    return out


# ---------------------------------------------------------------------------
# Test 7C: Multi-Rate 1 kHz Fast Wire/Audio Organ Bridged to 30 Hz Cortex
# ---------------------------------------------------------------------------
class MultiRateWireToCortex(nn.Module):
    """64-node 1 kHz fast resonant wire organ (dt=1ms, 33 substeps/frame) bridged via zero-current
    gated-rail bus into a 64-node 30 Hz slow cortex! Decodes raw 1-wire tones WITHOUT any FFT!"""

    def __init__(self, n_fast: int = 64, n_slow: int = 64, seed: int = 42, device: str = "cuda"):
        super().__init__()
        self.nf, self.ns = n_fast, n_slow
        g = torch.Generator(device=device).manual_seed(seed)

        def make_organ(n, cmin, cmax, drive=1.0):
            m = _logit(min(0.4, drive / (0.3 * n)))
            wu = nn.Parameter(torch.empty(n, n, device=device).normal_(m, 1.0, generator=g))
            wd = nn.Parameter(torch.empty(n, n, device=device).normal_(m, 1.0, generator=g))
            sign = torch.where(torch.rand(n, generator=g, device=device) < 0.5, -1.0, 1.0)
            a = nn.Parameter(sign * (6.0 + 6.0 * torch.rand(n, generator=g, device=device)))
            b = nn.Parameter(-a.data * (0.3 + 0.4 * torch.rand(n, generator=g, device=device)))
            u = torch.rand(n, generator=g, device=device)
            c = nn.Parameter(torch.log(u.clamp(0.05, 0.95) / (1.0 - u.clamp(0.05, 0.95))))
            wb = nn.Parameter(torch.full((n,), _logit(0.02), device=device))
            wl = nn.Parameter(torch.full((n,), _logit(0.02), device=device))
            return nn.ParameterDict(dict(w_up=wu, w_dn=wd, a=a, b=b, c=c, w_bias=wb, w_leak=wl)), (cmin, cmax)

        self.fast, self.fast_c = make_organ(n_fast, 0.0008, 0.025, drive=2.0)
        self.slow, self.slow_c = make_organ(n_slow, 0.030, 0.400, drive=1.0)
        # Direct strong rectified input drive into first 16 fast resonator/filter nodes across log-spaced tau!
        with torch.no_grad():
            self.fast["c"][:16] = torch.linspace(-3.5, 3.0, 16, device=device)
            self.fast["w_up"][:, :2] = _logit(0.25)
            self.fast["w_dn"][:, :2] = _logit(0.25)

        # Zero-current gated-rail bus: fast organ gates -> slow cortex rails!
        m_bus = _logit(min(0.4, 0.8 / (0.3 * n_fast)))
        self.bus_up = nn.Parameter(torch.empty(n_slow, n_fast, device=device).normal_(m_bus, 1.0, generator=g))
        self.bus_dn = nn.Parameter(torch.empty(n_slow, n_fast, device=device).normal_(m_bus, 1.0, generator=g))
        self.in_gain = nn.Parameter(torch.tensor(1.5, device=device))
        self.beta = nn.Parameter(torch.tensor(10.0, device=device))

    def _phys(self, org, c_rng):
        cmin, cmax = c_rng
        span = math.log(cmax / cmin)
        C = cmin * torch.exp(torch.sigmoid(org["c"]) * span)
        return (org["a"], org["b"], G_MAX * torch.sigmoid(org["w_up"]), G_MAX * torch.sigmoid(org["w_dn"]),
                G_MAX * torch.sigmoid(org["w_bias"]), G_MAX * torch.sigmoid(org["w_leak"]), -1.0 / C)

    def _step(self, v, P, I, dt, extra_up=None, extra_dn=None):
        a, b, Wu, Wd, up0, dn0, negC = P

        def op(vg, vin, k):
            s = torch.sigmoid(torch.addcmul(b, a, vg))
            up = s @ Wu.T + up0
            dn = s @ Wd.T + dn0
            if extra_up is not None:
                up = up + extra_up
            if extra_dn is not None:
                dn = dn + extra_dn
            tot = (up + dn).clamp_min(_TINY)
            return torch.addcmul(vin, torch.expm1(tot * (negC * k)), (up + I) / tot - vin, value=-1.0), s

        vm, _ = op(v, v, 0.5 * dt)
        return op(vm, v, dt)

    def forward_window(self, wire_1khz: torch.Tensor, fast_substeps_per_ms: int = 1):
        """wire_1khz: (B, T_ms) raw analog current on ONE wire at 1 kHz (e.g., 165 ms = 5 x 33ms frames)."""
        B, T_ms = wire_1khz.shape
        dev = wire_1khz.device
        Pf = self._phys(self.fast, self.fast_c)
        Ps = self._phys(self.slow, self.slow_c)
        Bu = G_MAX * torch.sigmoid(self.bus_up)
        Bd = G_MAX * torch.sigmoid(self.bus_dn)

        vf = torch.full((B, self.nf), 0.5, device=dev)
        vs = torch.full((B, self.ns), 0.5, device=dev)
        I_zero_s = torch.zeros(B, self.ns, device=dev)
        dt_f = 0.001 / fast_substeps_per_ms
        gain = F.softplus(self.in_gain)

        s_acc = torch.zeros(B, self.nf, device=dev)
        cnt = 0
        for t in range(T_ms):
            # Rectified push-pull wire injection onto nodes 0 (+) and 1 (-) of the 1 kHz fast organ
            w = wire_1khz[:, t]
            I_f = torch.zeros(B, self.nf, device=dev)
            I_f[:, 0] = F.relu(w) * gain
            I_f[:, 1] = F.relu(-w) * gain
            for _ in range(fast_substeps_per_ms):
                vf, sf = self._step(vf, Pf, I_f, dt_f)
            s_acc = s_acc + sf
            cnt += 1
            # Every 33 ms (= 30 Hz cortex tick!), tick the slow cortex using averaged fast gate bus!
            if cnt == 33:
                sf_avg = s_acc / 33.0
                vs, _ = self._step(vs, Ps, I_zero_s, 0.033, extra_up=sf_avg @ Bu.T, extra_dn=sf_avg @ Bd.T)
                s_acc.zero_()
                cnt = 0
        # 4-class logits from slow cortex output nodes 0..3
        return self.beta * vs[:, :4]


def run_test_7c_multirate_1khz(device: str) -> dict:
    print("\n=== TEST 7C: Multi-Rate 1 kHz Fast Wire Organ -> 30 Hz Slow Cortex (Zero FFT!) ===", flush=True)
    freqs = [18.0, 42.0, 85.0, 155.0]  # 4 distinct continuous raw wire tones!
    T_ms = 165  # 5 x 33 ms frames (= 165 exact 1 kHz steps)
    model = MultiRateWireToCortex(n_fast=64, n_slow=64, seed=42, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)

    t_grid = torch.arange(T_ms, device=device, dtype=torch.float32) * 0.001  # (T_ms,)

    def sample_batch(B: int, noise_std: float = 0.05, rng_seed: int | None = None):
        g = torch.Generator(device=device)
        if rng_seed is not None:
            g.manual_seed(rng_seed)
        y = torch.randint(0, len(freqs), (B,), generator=g, device=device)
        f_hz = torch.tensor(freqs, device=device)[y].unsqueeze(1)
        phase = torch.rand(B, 1, generator=g, device=device) * (2.0 * math.pi)
        amp = 0.75 + 0.50 * torch.rand(B, 1, generator=g, device=device)  # random loudness 0.75x - 1.25x!
        wire = amp * torch.sin(2.0 * math.pi * f_hz * t_grid.unsqueeze(0) + phase)
        if noise_std > 0:
            wire = wire + noise_std * torch.randn(wire.shape, generator=g, device=device)
        return wire, y

    t0 = time.perf_counter()
    for step in range(1, 441):
        wire, y = sample_batch(64, noise_std=0.08)
        opt.zero_grad(set_to_none=True)
        logits = model.forward_window(wire, fast_substeps_per_ms=1)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 110 == 0:
            acc = (logits.argmax(dim=-1) == y).float().mean().item()
            print(f"  [1kHz->30Hz] step {step:3d}/440 loss={loss.item():.3f} train_acc={acc:.3f}", flush=True)

    with torch.no_grad():
        w_clean, y_clean = sample_batch(256, noise_std=0.0, rng_seed=1001)
        w_noisy, y_noisy = sample_batch(256, noise_std=0.20, rng_seed=1002)
        p_1ms = model.forward_window(w_clean, fast_substeps_per_ms=1).argmax(dim=-1)
        p_05ms = model.forward_window(w_clean, fast_substeps_per_ms=2).argmax(dim=-1)
        p_noisy = model.forward_window(w_noisy, fast_substeps_per_ms=1).argmax(dim=-1)
        acc_clean_1ms = (p_1ms == y_clean).float().mean().item()
        acc_clean_05ms = (p_05ms == y_clean).float().mean().item()
        acc_noisy = (p_noisy == y_noisy).float().mean().item()
        agree_1_to_05 = (p_1ms == p_05ms).float().mean().item()

        # Latency benchmark: 33 exact 1 kHz steps + 1 cortex tick (one 33.3 ms real-time frame, B=1)
        w1 = w_clean[:1, :33]
        for _ in range(10):
            model.forward_window(w1, fast_substeps_per_ms=1)
        if device == "cuda":
            torch.cuda.synchronize()
        lt0 = time.perf_counter()
        for _ in range(50):
            model.forward_window(w1, fast_substeps_per_ms=1)
        if device == "cuda":
            torch.cuda.synchronize()
        frame_1khz_ms = (time.perf_counter() - lt0) * 1000.0 / 50.0

    out = dict(
        freqs_hz=freqs,
        acc_clean_1ms=acc_clean_1ms,
        acc_clean_05ms_halfstep=acc_clean_05ms,
        acc_noisy_sigma020=acc_noisy,
        step_1ms_to_05ms_agreement=agree_1_to_05,
        realtime_33steps_plus_cortex_ms=frame_1khz_ms,
        pct_of_30hz_frame=frame_1khz_ms / 33.33 * 100.0,
        train_seconds=round(time.perf_counter() - t0, 1),
        passed=bool(acc_clean_1ms >= 0.92 and acc_noisy >= 0.85 and agree_1_to_05 >= 0.90),
    )
    print(f"  1kHz->30Hz Result: clean(1ms)={acc_clean_1ms:.3f}, halfstep(0.5ms)={acc_clean_05ms:.3f} "
          f"(agree={agree_1_to_05:.3f}), noisy(sigma=0.20)={acc_noisy:.3f} | "
          f"33x1kHz+cortex latency={frame_1khz_ms:.2f} ms ({out['pct_of_30hz_frame']:.1f}% of frame)", flush=True)
    return out


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    r7a = run_test_7a_fp64_memory(dev)
    r7b = run_test_7b_dual_cuda_streams(dev)
    r7c = run_test_7c_multirate_1khz(dev)
    report = dict(
        device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        test_7a_fp64_memory=r7a,
        test_7b_dual_cuda_streams=r7b,
        test_7c_multirate_1khz=r7c,
        all_passed=bool(r7a["passed"] and r7b["passed"] and r7c["passed"]),
        total_seconds=round(time.perf_counter() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== EXP7 COMPLETE: all_passed={report['all_passed']} ({report['total_seconds']}s) -> {OUT_PATH} ===",
          flush=True)


if __name__ == "__main__":
    main()
