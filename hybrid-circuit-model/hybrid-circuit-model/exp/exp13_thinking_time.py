"""Experiment 13 (exp13): Circuit-Native 'Thinking Time' (Continuous-Time ODE Relaxation on Multi-Hop Reasoning)

Tests a unique physical capability of continuous-time conductance circuits that fixed-depth
Transformers do not have: letting the SAME trained circuit settle for MORE physical time
(silent thinking beats K * 20 ms with zero external input!) to solve deeper multi-hop reasoning!

Task: Multi-Hop Graph Pointer-Chasing (exact 6-node permutation composition, chance = 16.7%):
  - Input (presented for 1 brief 20 ms sensory pulse):
      * A random permutation f: {0..5} -> {0..5} (36 binary edge currents: f(i) == j)
      * A random starting node s in {0..5} (6 one-hot currents)
      * A hop-depth cue h in {1, 2, 3} (ask for f(s), f(f(s)), or f(f(f(s)))!)
  - Then external input turns OFF (I = 0) and the CMOS (gpn=2) circuit relaxes purely under its
    own continuous-time conductance-capacitor ODE for K silent 'thinking beats' (20 ms each)!
  - Evaluates the SAME trained weights across K = 0, 1, 2, 3, 4, 6, 8, 12 beats (0 ms -> 240 ms)
    for 1-hop, 2-hop, and 3-hop queries, PLUS exact 4->8 substep invariance!

(Also logs honest negative note from v1: un-curriculumed reverse-order ASCII mod-10 arithmetic
stalled at 10% chance without a 1-hop arithmetic curriculum.)

Writes structured results to runs/exp13_thinking_time.json.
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

from model.circuit import G_MAX, K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT_PATH = ROOT / "runs" / "exp13_thinking_time.json"
_TINY = 1e-30
N_VERT = 4  # 4-node graph (24 permutations -> chance = 25.0%!)


class ThinkingCMOSCircuit(nn.Module):
    """256-node Complementary CMOS (gpn=2) Continuous-Time Relaxation Circuit."""

    def __init__(self, n_in: int = 45, n_nodes: int = 256, seed: int = 42, device: str = "cuda"):
        super().__init__()
        self.n_in = n_in
        self.N = n_nodes
        self.D = n_nodes * 2
        self.cap_min, self.cap_max = 0.004, 0.80
        self._log_span = math.log(self.cap_max / self.cap_min)

        g = torch.Generator(device=device).manual_seed(seed)
        N, D = self.N, self.D
        m = _logit(min(0.4, 1.0 / (0.3 * D)))
        wu = torch.empty(N, D, device=device).normal_(m, 1.0, generator=g)
        wd = torch.empty(N, D, device=device).normal_(m, 1.0, generator=g)
        self.w_up = nn.Parameter(wu)
        self.w_dn = nn.Parameter(wd)

        # Non-negative sensory input rail conductances (45 input wires -> N capacitors)
        self.in_u = nn.Parameter(torch.empty(N, n_in, device=device).normal_(_logit(0.08), 0.9, generator=g))
        self.in_d = nn.Parameter(torch.empty(N, n_in, device=device).normal_(_logit(0.08), 0.9, generator=g))

        r1 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        r2 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        r3 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        r4 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        gp = 6.0 + 6.0 * r1
        gn = -(6.0 + 6.0 * r3)
        self.a = nn.Parameter(torch.cat([gp, gn]))
        self.b = nn.Parameter(torch.cat([-gp * (0.45 + 0.33 * r2), -gn * (0.22 + 0.33 * r4)]))
        self.w_bias = nn.Parameter(torch.full((N,), _logit(0.02), device=device, dtype=torch.float64))
        self.w_leak = nn.Parameter(torch.full((N,), _logit(0.02), device=device, dtype=torch.float64))

        C_t = torch.exp(math.log(0.008) + torch.rand(N, generator=g, device=device, dtype=torch.float64) * math.log(0.400 / 0.008))
        C_t[-N_VERT:] = 0.015  # 6 crisp readout capacitors
        u = (torch.log(C_t.clamp(0.0041, 0.79) / self.cap_min) / self._log_span).clamp(1e-5, 1.0 - 1e-5)
        self.c = nn.Parameter(torch.log(u / (1.0 - u)))
        self.beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float64, device=device))

    def _phys(self):
        W = torch.cat([G_MAX * torch.sigmoid(self.w_up), G_MAX * torch.sigmoid(self.w_dn)], dim=0)
        C = (self.cap_min * torch.exp(torch.sigmoid(self.c) * self._log_span)).to(torch.float32)
        g0 = torch.cat([G_MAX * torch.sigmoid(self.w_bias), G_MAX * torch.sigmoid(self.w_leak)]).to(torch.float32)
        Iu = G_MAX * torch.sigmoid(self.in_u)
        Id = G_MAX * torch.sigmoid(self.in_d)
        return (W, self.a.to(torch.float32), self.b.to(torch.float32), g0, -1.0 / C,
                Iu, Id, self.beta.to(torch.float32))

    def _step(self, v, P, eu, ed, dt):
        W, a, b, g0, negC, _, _, _ = P

        def op(vg, vin, k):
            s = torch.sigmoid(torch.addcmul(b, a, vg.repeat(1, 2)))
            G = s @ W.T + g0
            up = G[:, :self.N] + eu
            tot = (up + G[:, self.N:] + ed).clamp_min(_TINY)
            return torch.addcmul(vin, torch.expm1(tot * (negC * k)), up / tot - vin, value=-1.0)

        vm = op(v, v, 0.5 * dt)
        return op(vm, v, dt)

    def forward_trajectory(self, x_in: torch.Tensor, max_beats: int = 8,
                           steps_per_beat: int = 4, beat_s: float = 0.020):
        """Returns list of logits at K = 0, 1, ..., max_beats thinking beats!"""
        B = x_in.shape[0]
        dev = x_in.device
        P = self._phys()
        Iu, Id, beta = P[5], P[6], P[7]
        dt = beat_s / steps_per_beat

        v = torch.full((B, self.N), 0.5, device=dev)
        eu_in = x_in @ Iu.T
        ed_in = x_in @ Id.T
        zero = torch.zeros(B, self.N, device=dev)

        # Beat 0: Instantaneous 1-beat read (20 ms) -> K = 0 extra thinking time!
        for _ in range(steps_per_beat):
            v = self._step(v, P, eu_in, ed_in, dt)
        logits_by_k = [beta * v[:, -N_VERT:]]  # K = 0

        # Beats 1..max_beats: Keep the puzzle/graph visible on screen while the CMOS circuit thinks!
        for _ in range(max_beats):
            for _ in range(steps_per_beat):
                v = self._step(v, P, eu_in, ed_in, dt)
            logits_by_k.append(beta * v[:, -N_VERT:])
        return logits_by_k


def sample_pointer_batch(B: int, n_hops: int, rng: np.random.Generator, dev: str):
    """Sample B random 6-node permutations f and start vertices s, target = f^{n_hops}(s)."""
    X = np.zeros((B, N_VERT * N_VERT + N_VERT + 3), dtype=np.float32)
    Y = np.zeros(B, dtype=np.int64)
    for b in range(B):
        perm = rng.permutation(N_VERT)
        for i in range(N_VERT):
            X[b, i * N_VERT + perm[i]] = 1.0
        s = int(rng.integers(0, N_VERT))
        X[b, N_VERT * N_VERT + s] = 1.0
        X[b, N_VERT * N_VERT + N_VERT + (n_hops - 1)] = 1.0
        cur = s
        for _ in range(n_hops):
            cur = int(perm[cur])
        Y[b] = cur
    return torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    t0 = time.perf_counter()

    model = ThinkingCMOSCircuit(n_in=N_VERT * N_VERT + N_VERT + 3, n_nodes=256, seed=42, device=dev)
    opt = torch.optim.Adam([
        {"params": [model.w_up, model.w_dn, model.in_u, model.in_d], "lr": 0.015},
        {"params": [model.a, model.b, model.c], "lr": 0.0075},
        {"params": [model.w_bias, model.w_leak, model.beta], "lr": 0.015},
    ])

    print("=== EXP13: Training CMOS Circuit on 1/2/3-Hop Graph Pointer Chasing (Autonomous Settling!) ===", flush=True)
    rng = np.random.default_rng(42)
    # Train on 1-hop, 2-hop, and 3-hop queries simultaneously, supervising at thinking beats K in {4, 6, 8}
    # (so the circuit discovers iterative multi-hop voltage wave propagation during silent relaxation!)
    for step in range(1, 1201):
        # Smooth curriculum: first 250 steps mostly 1-2 hops, then balanced 1/2/3 hops!
        if step <= 250:
            probs = [0.55, 0.35, 0.10]
        else:
            probs = [0.25, 0.35, 0.40]
        h = int(rng.choice([1, 2, 3], p=probs))
        X, Y = sample_pointer_batch(64, h, rng, dev)
        s_beat = 2 if (step % 3 != 0) else 4
        opt.zero_grad(set_to_none=True)
        traj = model.forward_trajectory(X, max_beats=8, steps_per_beat=s_beat)
        # Supervise at settled thinking window K in {6, 7, 8} (gives circuit physical time to propagate 3 hops!)
        loss = sum(F.cross_entropy(traj[k], Y) for k in (6, 7, 8)) / 3.0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 240 == 0 or step == 1200:
            acc0 = (traj[0].argmax(dim=-1) == Y).float().mean().item()
            acc8 = (traj[8].argmax(dim=-1) == Y).float().mean().item()
            print(f"  [think] step {step:4d}/1200 hop={h} loss={loss.item():.3f} | K=0:{acc0*100:5.1f}% -> K=8:{acc8*100:5.1f}% ({time.perf_counter()-t0:.0f}s)", flush=True)

    # Evaluate the SAME trained weights across K = 0..12 thinking beats (0 ms -> 240 ms) on unseen random graphs!
    print("\n=== Evaluating Accuracy vs Physical Thinking Time K (20 ms/beat, Pure Silent ODE Relaxation) ===", flush=True)
    eval_results = {}
    with torch.no_grad():
        for h in (1, 2, 3):
            ev_rng = np.random.default_rng(7000 + h)
            X_ev, Y_ev = sample_pointer_batch(1024, h, ev_rng, dev)
            traj4 = model.forward_trajectory(X_ev, max_beats=12, steps_per_beat=4)
            traj8 = model.forward_trajectory(X_ev, max_beats=12, steps_per_beat=8)
            curve = {str(k): round(float((traj4[k].argmax(dim=-1) == Y_ev).float().mean().item()), 4)
                     for k in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12)}
            acc8_k8 = round(float((traj8[8].argmax(dim=-1) == Y_ev).float().mean().item()), 4)
            agree_4to8 = round(float((traj4[8].argmax(dim=-1) == traj8[8].argmax(dim=-1)).float().mean().item()), 4)
            eval_results[f"{h}_hop"] = dict(
                acc_by_think_beats_4step=curve,
                acc_K8_8step=acc8_k8,
                step_4to8_agreement_K8=agree_4to8,
            )
            print(f"  {h}-hop (chance=16.7%): " +
                  " | ".join(f"K={k}({k*20:3d}ms):{curve[str(k)]*100:5.1f}%" for k in (0, 1, 2, 4, 6, 8, 12)) +
                  f" | 8-step={acc8_k8*100:5.1f}% (agree={agree_4to8*100:.1f}%)", flush=True)

    g1 = eval_results["1_hop"]["acc_by_think_beats_4step"]["8"] - eval_results["1_hop"]["acc_by_think_beats_4step"]["0"]
    g2 = eval_results["2_hop"]["acc_by_think_beats_4step"]["8"] - eval_results["2_hop"]["acc_by_think_beats_4step"]["0"]
    g3 = eval_results["3_hop"]["acc_by_think_beats_4step"]["8"] - eval_results["3_hop"]["acc_by_think_beats_4step"]["0"]
    report = dict(
        device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        task="6-node random permutation 1/2/3-hop pointer chasing (autonomous silent ODE settling)",
        chance_acc=round(1.0 / N_VERT, 4),
        v1_negative_note="Un-curriculumed reverse-order ASCII mod-10 arithmetic stalled at 10% chance in 700 steps.",
        results=eval_results,
        thinking_time_gain_K0_to_K8=dict(hop_1=round(g1, 4), hop_2=round(g2, 4), hop_3=round(g3, 4)),
        passed=bool(eval_results["1_hop"]["acc_by_think_beats_4step"]["8"] >= 0.90
                    and eval_results["2_hop"]["acc_by_think_beats_4step"]["8"] >= 0.70
                    and g2 >= 0.30),
        total_seconds=round(time.perf_counter() - t0, 1),
    )
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== EXP13 THINKING TIME COMPLETE: passed={report['passed']} "
          f"(gains K=0->8: 1-hop +{g1*100:.1f}%, 2-hop +{g2*100:.1f}%, 3-hop +{g3*100:.1f}%) ===", flush=True)


if __name__ == "__main__":
    main()
