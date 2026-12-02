"""Pass tests for the GPU matrix form (model/gpu_circuit.py). Needs PyTorch.

    python tests/test_gpu_circuit.py

The matrix form must take the same steps as exact_step. It is checked in 64-bit
on W1's wave-making part (W1 without its two node-to-node write links, so the
rings, the ramp and both outputs), on a random rail-only circuit, and on a dense
matrix-form circuit written back out link by link. Its gradients are checked
against finite differences, and the mixed-precision mode (32-bit weights, 64-bit
state) against the all-64-bit run. On a GPU it must give the same step as on
the CPU; timings are reported, not judged. Tolerances, fixed before the first run:

    one step from the same state, 64-bit            <= 1e-12 V
    a whole 3 s run of W1's wave part, 64-bit       <= 1e-9  V
    gradients against finite differences            <= 1e-5 relative
    32-bit weights: W1's wave features              within 0.1% of range
    32-bit weights: a held node's 10 s drift        within 1% of exact

Writes only runs/gpu_circuit_tests.json.
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.circuit import GATED, LEARNED, Circuit, Topology  # noqa: E402
from model.gpu_circuit import GateCircuit  # noqa: E402
from model.update import simulate  # noqa: E402
from model.wave import build_wave_topology  # noqa: E402
from tasks.streams import COMMANDS, make_events, stream_fn  # noqa: E402
from tasks.waves import WaveConfig, brightness, initial_states, log_rate  # noqa: E402

TOL_STEP, TOL_RUN, TOL_GRAD, TOL_FEATURE_PCT, TOL_DRIFT = 1e-12, 1e-9, 1e-5, 0.1, 0.01
CFG = WaveConfig()
DT = 0.001
F8 = torch.float64


def w1_wave_part():
    """W1 with its two node-to-node write links removed: a rail-only circuit that makes W1's waves."""
    topo = build_wave_topology()
    s = np.load(ROOT / "runs" / "w1_final.npz")
    keep = ~(np.asarray(topo.edges) < topo.n).all(axis=1)
    part = Topology(names=topo.names, edges=topo.edges[keep], kind=topo.kind[keep], gate=topo.gate[keep],
                    fixed_g=topo.fixed_g[keep], roles=topo.roles, cap_min=topo.cap_min, cap_max=topo.cap_max)
    p = dict(w=s["w"][keep], a=s["a"][keep], b=s["b"][keep], c=s["c"].copy(), k=s["k"].copy())
    return Circuit(part), p, [topo.tags[e] for e in np.nonzero(~keep)[0]]


def rail_only(n, rng, k=5):
    SRC, GND = n, n + 1
    rows = []
    for i in range(n):
        rows.append((i, GND, LEARNED, -1))
        rows.append((SRC, i, LEARNED, -1))
        for _ in range(k):
            rows.append((SRC, i, GATED, int(rng.integers(0, n))))
            rows.append((i, GND, GATED, int(rng.integers(0, n))))
    rows = np.array(rows)
    topo = Topology(names=["W", "D"] + [f"N{i}" for i in range(n - 2)], edges=rows[:, :2], kind=rows[:, 2],
                    gate=rows[:, 3], fixed_g=np.zeros(len(rows)), roles=dict(W=0, D=1, OUT1=2, OUT2=3, OFF=4),
                    cap_min=0.002, cap_max=0.2)
    E = topo.E
    p = dict(w=rng.normal(-1.0, 1.5, E), a=rng.normal(0.0, 8.0, E), b=rng.normal(-2.0, 2.0, E),
             c=rng.normal(0.0, 1.5, n), k=rng.normal(0.0, 1.0, 2))
    return Circuit(topo), p


def compare(circ, p, gc, v0, u_fn, duration, dt=DT):
    """exact_step against the matrix form in 64-bit: a free run, and single steps from the same state."""
    _, ta = simulate(circ, p, v0, u_fn, duration, dt, method="exact")
    P = gc.physical()
    v = torch.tensor(v0, dtype=F8)
    one = run = 0.0
    with torch.no_grad():
        for s in range(ta.shape[1] - 1):
            I = torch.tensor(circ.injected(p, u_fn(s * dt + 0.5 * dt)), dtype=F8)
            v = gc.step(v, I, dt, P)
            run = max(run, float(np.abs(v.numpy() - ta[:, s + 1]).max()))
            v1 = gc.step(torch.tensor(ta[:, s], dtype=F8), I, dt, P)
            one = max(one, float(np.abs(v1.numpy() - ta[:, s + 1]).max()))
    return dict(nodes=int(circ.topo.n), links=int(circ.topo.E), gate_signals=int(gc.D), rows=int(ta.shape[0]),
                steps=int(ta.shape[1] - 1), step_ms=dt * 1000, one_step_max_V=one, free_run_max_V=run,
                voltage_span=[float(ta.min()), float(ta.max())])


def random_commands(rng, B, K, first, spacing):
    cmds = [[str(rng.choice(list(COMMANDS))) for _ in range(K)] for _ in range(B)]
    onsets = [[first + spacing * k for k in range(K)] for _ in range(B)]
    return stream_fn(make_events(cmds, onsets))


def gradient_check(rng):
    gc = GateCircuit.dense(6, gates_per_node=2, seed=2, weight_dtype=F8)
    g = torch.Generator().manual_seed(5)
    v0 = torch.rand(2, 6, generator=g, dtype=F8)
    I = 0.05 * torch.randn(2, 6, generator=g, dtype=F8)
    proj = torch.randn(2, 6, generator=g, dtype=F8)

    def loss():
        v, _ = gc.run(v0, 30, 0.005, current=I)
        return (v * proj).sum()

    gc.zero_grad()
    loss().backward()
    worst, rows = 0.0, []
    for name, prm in gc.named_parameters():
        grad, flat = prm.grad.reshape(-1), prm.data.reshape(-1)
        for i in torch.topk(grad.abs(), min(5, grad.numel())).indices.tolist():   # each parameter's largest gradients
            old, h = flat[i].item(), 1e-6
            with torch.no_grad():
                flat[i] = old + h
                up = loss().item()
                flat[i] = old - h
                down = loss().item()
                flat[i] = old
            numeric, analytic = (up - down) / (2 * h), grad[i].item()
            rel = abs(numeric - analytic) / (abs(numeric) + abs(analytic))
            worst = max(worst, rel)
            rows.append(dict(parameter=name, index=int(i), analytic=analytic, numeric=numeric, rel_err=rel))
    sizes = [abs(r["analytic"]) for r in rows]
    return dict(worst_rel_err=worst, checked=len(rows), parameters=sorted({r["parameter"] for r in rows}),
                largest_gradient=max(sizes), smallest_gradient_checked=min(sizes))


def wave_features(rec, dt=DT):
    n = int(round(CFG.win / dt))
    b1, _ = brightness(rec[:, -n:, 0])
    lf2, ok, _ = log_rate(rec[:, -n:, 1], CFG.theta2, dt)
    return b1, lf2, ok


def feature_gap(ref, other):
    """Largest difference in line 1 brightness and line 2 log rate, as % of each feature's range."""
    b_ref, f_ref, ok_ref = wave_features(ref)
    b, f, ok = wave_features(other)
    both = ok_ref & ok
    return dict(brightness_pct_of_range=float(np.abs(b - b_ref).max() / CFG.b_range * 100),
                rate_pct_of_range=float(np.abs(f - f_ref)[both].max() / (CFG.f_hi - CFG.f_lo) * 100) if both.any() else None,
                rows_with_a_rate=int(both.sum()), max_state_diff_V=float(np.abs(other - ref).max()))


def mixed_precision(circ, gc, v0, device="cpu", weight_dtypes=(torch.float32,)):
    """W1's wave part for 3 s with 64-bit state: 64-bit weights against lower-precision weights."""
    r = circ.topo.roles
    record = [r["OUT1"], r["OUT2"]]
    gc = copy.deepcopy(gc).to(device)
    v = torch.tensor(v0, dtype=F8, device=device)
    out = {}
    with torch.no_grad():
        _, ref = gc.run(v, 3000, DT, record=record, P=gc.physical())
        for wd in weight_dtypes:
            _, rec = gc.run(v, 3000, DT, record=record, P=gc.physical(weight_dtype=wd))
            out[str(wd).split(".")[-1]] = feature_gap(ref.cpu().numpy(), rec.cpu().numpy())
    return out


def held_node():
    """Two memory nodes that only leak through a closed gate, for 10 s. The drift is known exactly.

    A fourth node has no links at all and a steady current into it, so it must charge by I t / C.
    """
    gc = GateCircuit(4, gate_node=[2, 2], cap_min=0.5, cap_max=0.5, weight_dtype=F8)
    with torch.no_grad():
        gc.a.copy_(torch.tensor([14.0, 14.0]))
        gc.b.copy_(torch.tensor([-7.0, -13.8]))               # off-state gate: about 9e-4 and 1e-6
        gc.w_dn[0, 0] = 1.0
        gc.w_dn[1, 1] = 1.0
        gc.dn_fixed[2] = 1.0                                   # the gate node sits at 0 V
        gc.bias_on.zero_()
        gc.leak_on.zero_()
    gc.mask_up = torch.zeros(4, 2, dtype=F8)
    gc.mask_dn = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=F8)
    sig = lambda x: 1.0 / (1.0 + math.exp(-x))               # noqa: E731
    exact = [0.6 * -math.expm1(-sig(1.0) * sig(b) * 10.0 / 0.5) for b in (-7.0, -13.8)]
    v0 = torch.tensor([[0.6, 0.6, 0.0, 0.2]], dtype=F8)
    current = torch.tensor([[0.0, 0.0, 0.0, 1e-3]], dtype=F8)
    charge_exact = 1e-3 * 10.0 / 0.5

    def run(weight_dtype, state_dtype):
        with torch.no_grad():
            v, _ = gc.run(v0.to(state_dtype), 10_000, DT, current=current.to(state_dtype),
                          P=gc.physical(weight_dtype=weight_dtype, state_dtype=state_dtype))
        return [float(0.6 - v[0, i].double()) for i in (0, 1)], float(v[0, 3].double() - 0.2)

    runs = {"64-bit weights, 64-bit state": run(F8, F8),
            "32-bit weights, 64-bit state": run(torch.float32, F8),
            "32-bit weights, 32-bit state": run(torch.float32, torch.float32)}
    return dict(leak_conductance=[sig(1.0) * sig(-7.0), sig(1.0) * sig(-13.8)], exact_drift_V=exact,
                drift_V={k: v[0] for k, v in runs.items()},
                rel_error={k: [abs(d - e) / e for d, e in zip(v[0], exact)] for k, v in runs.items()},
                isolated_node=dict(exact_charge_V=charge_exact, charge_V={k: v[1] for k, v in runs.items()},
                                   rel_error={k: abs(v[1] - charge_exact) / charge_exact for k, v in runs.items()}))


def gpu_section(circ, p, gc, v0):
    if not torch.cuda.is_available():
        return dict(skipped="no CUDA device")
    dev = "cuda"
    out = dict(device=torch.cuda.get_device_name(0))
    # the same step on the GPU as on the CPU
    I = torch.tensor(circ.injected(p, np.zeros((v0.shape[0], 2))), dtype=F8)
    v = torch.tensor(v0, dtype=F8)
    with torch.no_grad():
        on_cpu = gc.step(v, I, DT)
        on_gpu = copy.deepcopy(gc).to(dev).step(v.to(dev), I.to(dev), DT).cpu()
    out["same_step_max_V"] = float((on_cpu - on_gpu).abs().max())
    out["w1_wave_part_16bit_weights"] = mixed_precision(circ, gc, v0, dev, (torch.float16,))["float16"]

    out["inference"] = []
    for n, raw, wd in ((4096, torch.float32, torch.float32), (8192, torch.float32, torch.float32),
                       (8192, torch.float16, torch.float16), (16384, torch.float16, torch.float16)):
        big = GateCircuit.dense(n, seed=0, weight_dtype=raw, device=dev)
        with torch.no_grad():
            P = big.physical(weight_dtype=wd)
            v = torch.rand(1, n, dtype=F8, device=dev)
            I = torch.zeros(1, n, dtype=F8, device=dev)
            for _ in range(10):
                v = big.step(v, I, DT, P)
            best = float("inf")
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(60):
                    v = big.step(v, I, DT, P)
                torch.cuda.synchronize()
                best = min(best, (time.perf_counter() - t0) / 60 * 1000)
        out["inference"].append(dict(nodes=n, links=big.links, weights=str(wd).split(".")[-1], ms_per_step=best,
                                     voltage_span=[float(v.min()), float(v.max())]))
        del big, P, v, I
        torch.cuda.empty_cache()

    n, B, T = 4096, 32, 100
    out["training_update"] = []
    for state in (F8, torch.float32):                             # 32-bit state: quicker and lighter, for training
        big = GateCircuit.dense(n, seed=0, device=dev)
        torch.cuda.reset_peak_memory_stats()
        v = torch.rand(B, n, dtype=state, device=dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        last, _ = big.run(v, T, DT)
        last.pow(2).mean().backward()
        torch.cuda.synchronize()
        out["training_update"].append(dict(nodes=n, links=big.links, rows=B, steps=T, state=str(state).split(".")[-1],
                                           seconds=time.perf_counter() - t0,
                                           peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                                           gradient_reached_weights=bool(big.w_up.grad.abs().sum() > 0)))
        del big, v, last
        torch.cuda.empty_cache()
    return out


def main():
    rng = np.random.default_rng(21)
    report = dict(tolerances=dict(one_step_V=TOL_STEP, free_run_V=TOL_RUN, gradient_rel=TOL_GRAD,
                                  feature_pct_of_range=TOL_FEATURE_PCT, held_drift_rel=TOL_DRIFT),
                  torch=torch.__version__)

    circ, p, dropped = w1_wave_part()
    gc = GateCircuit.from_circuit(circ, p)
    B = 8
    v0 = initial_states(circ, B, rng)
    report["w1_wave_part"] = dict(links_left_out=dropped,
                                  step_1ms=compare(circ, p, gc, v0, random_commands(rng, B, 3, 0.6, 0.7), 3.0, 0.001),
                                  step_half_ms=compare(circ, p, gc, v0, random_commands(rng, B, 1, 0.3, 0.7), 1.0, 0.0005))

    rc, rp = rail_only(60, rng)
    phase = np.arange(4)[:, None]
    wave = lambda t: np.sin(2 * np.pi * 7.0 * t + phase) * np.ones((1, 2))        # noqa: E731
    report["random_rail_only"] = compare(rc, rp, GateCircuit.from_circuit(rc, rp), rng.uniform(0.0, 1.0, (4, 60)), wave, 1.5)

    dense = GateCircuit.dense(24, gates_per_node=2, seed=1, weight_dtype=F8)
    dc, dp = dense.to_circuit()
    dp["k"] = np.array([0.5, -0.5])
    report["dense_written_out"] = compare(dc, dp, dense, rng.uniform(0.0, 1.0, (4, 24)), wave, 1.0)

    report["gradients"] = gradient_check(rng)
    report["weights_32bit_state_64bit"] = mixed_precision(circ, gc, v0)["float32"]
    report["held_node"] = held_node()
    report["gpu"] = gpu_section(circ, p, gc, v0)

    w, mp, held, gpu = report["w1_wave_part"], report["weights_32bit_state_64bit"], report["held_node"], report["gpu"]
    feats = [mp["brightness_pct_of_range"]] + ([mp["rate_pct_of_range"]] if mp["rate_pct_of_range"] is not None else [])
    checks = {
        "W1's wave part: one step within 1e-12 V of exact_step (1 ms and 0.5 ms steps)":
            max(w["step_1ms"]["one_step_max_V"], w["step_half_ms"]["one_step_max_V"]) <= TOL_STEP,
        "W1's wave part: whole 3 s run within 1e-9 V of exact_step": w["step_1ms"]["free_run_max_V"] <= TOL_RUN,
        "Random rail-only circuit and dense circuit: one step within 1e-12 V":
            max(report["random_rail_only"]["one_step_max_V"], report["dense_written_out"]["one_step_max_V"]) <= TOL_STEP,
        "Gradients match finite differences within 1e-5": report["gradients"]["worst_rel_err"] <= TOL_GRAD,
        "32-bit weights, 64-bit state: W1's wave features within 0.1% of range": max(feats) <= TOL_FEATURE_PCT,
        "32-bit weights, 64-bit state: a held node's drift within 1% of exact":
            max(held["rel_error"]["32-bit weights, 64-bit state"]) <= TOL_DRIFT,
        "A node with no links charges from a steady current exactly (within 1e-9)":
            held["isolated_node"]["rel_error"]["64-bit weights, 64-bit state"] <= 1e-9,
        "The GPU takes the same step as the CPU within 1e-12 V":
            None if "skipped" in gpu else gpu["same_step_max_V"] <= TOL_STEP,
    }
    report["checks"] = checks

    print(json.dumps(report, indent=1, default=float))
    print()
    for name, ok in checks.items():
        print(f"  {'SKIP' if ok is None else 'PASS' if ok else 'FAIL'}  {name}")
    (ROOT / "runs" / "gpu_circuit_tests.json").write_text(json.dumps(report, indent=2, default=float))
    return 0 if all(ok is not False for ok in checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
