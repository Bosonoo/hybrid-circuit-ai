"""Phase 1A Ablation: Log-space capacitances + L1(G) sparse prior + 4x slower 1D physics LR.

Benchmarked apples-to-apples against the locked 2,048-node pilot_circuit (1.381 bpc, 8-step delta +0.141)
and optionally 4,096-node main_circuit_s42 (1.283 bpc, 8-step delta +0.094) on TinyStories-valid.txt.

Leaves all locked lang/ and model/ files 100% untouched.
"""
from __future__ import annotations

import argparse
import collections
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

from lang.chars import Vocab, floor_bits, load_text, n_batches, split_text, stream_batches  # noqa: E402
from lang.circuit_lm import CircuitLM  # noqa: E402
from model.circuit import G_MAX, K_MAX, V_S  # noqa: E402
from model.gpu_circuit import Physical  # noqa: E402

DATA = ROOT.parents[2] / "data"
TEXT_PATH = DATA / "tinystories" / "TinyStories-valid.txt"


class LogCapCircuitLM(CircuitLM):
    """CircuitLM with log-space capacitances (matched physical init at t=0) and P_short/sparsity diagnostics."""

    def __init__(self, vocab_size, nodes, seed=42, cap_min=0.002, cap_max=0.5, in_drive=0.3, slow_share=0.15,
                 device="cpu"):
        super().__init__(vocab_size, nodes, seed=seed, cap_min=cap_min, cap_max=cap_max,
                         in_drive=in_drive, slow_share=slow_share, device=device)
        # Convert initial linear c -> exact equivalent log-space c so step-0 capacitances match locked CircuitLM!
        with torch.no_grad():
            c_lin = self.gc.c.data
            C_init = self.gc.cap_min + (self.gc.cap_max - self.gc.cap_min) * torch.sigmoid(c_lin)
            log_ratio = math.log(self.gc.cap_max / float(self.gc.cap_min[0].item()))
            u = (torch.log(C_init / self.gc.cap_min) / log_ratio).clamp(1e-6, 1.0 - 1e-6)
            self.gc.c.copy_(torch.log(u / (1.0 - u)))
        self._log_cap_span = math.log(self.gc.cap_max / float(self.gc.cap_min[0].item()))

    def physical_logcap(self, state_dtype=torch.float32):
        gc = self.gc
        Wu = G_MAX * torch.sigmoid(gc.w_up)
        Wd = G_MAX * torch.sigmoid(gc.w_dn)
        if gc.mask_up is not None:
            Wu, Wd = Wu * gc.mask_up.to(Wu.dtype), Wd * gc.mask_dn.to(Wd.dtype)
        W = torch.cat([Wu, Wd], dim=0)
        C = gc.cap_min * torch.exp(torch.sigmoid(gc.c) * self._log_cap_span)
        up0 = gc.up_fixed + G_MAX * torch.sigmoid(gc.w_bias) * gc.bias_on
        dn0 = gc.dn_fixed + G_MAX * torch.sigmoid(gc.w_leak) * gc.leak_on
        C, up0, dn0 = C.to(state_dtype), up0.to(state_dtype), dn0.to(state_dtype)
        return Physical(W, gc.a.to(state_dtype), gc.b.to(state_dtype), C, up0, dn0, torch.cat([up0, dn0]), -1.0 / C), Wu, Wd

    def chunk_loss_with_reg(self, x, y, v, steps_per_char=2, dt=0.01, l1_g=1.0):
        P, Wu, Wd = self.physical_logcap(state_dtype=v.dtype)
        k = (K_MAX * torch.sigmoid(self.in_gain)).to(v.dtype)
        beta = self.beta.to(v.dtype)
        total = 0.0
        for t in range(x.shape[1]):
            I = F.one_hot(x[:, t], self.n).to(v.dtype) * k
            for _ in range(steps_per_char):
                v = self.gc.step(v, I, dt, P)
            total = total + F.cross_entropy(beta * v[:, -self.V:], y[:, t], reduction="sum")
        ce_bits = total / (x.numel() * math.log(2.0))
        if l1_g > 0.0:
            # L1 on physical conductances (excluding masked input rows)
            mean_g = 0.5 * (Wu[self.V:].mean() + Wd[self.V:].mean())
            reg = l1_g * mean_g
        else:
            reg = torch.zeros((), device=v.device, dtype=v.dtype)
        return ce_bits, reg, v

    @torch.no_grad()
    def diagnostics(self, ids, dev, steps_per_char=4, dt=0.005, B=64, L=50, n_chunks=4):
        """Measure held-out sparsity, capacitance quantiles, and passive P_short rail contention."""
        P, Wu, Wd = self.physical_logcap(state_dtype=torch.float32)
        W_act = torch.cat([Wu[self.V:], Wd[self.V:]], dim=0)
        mean_G = float(W_act.mean().item())
        frac_gt_1e2 = float((W_act > 0.01 * G_MAX).float().mean().item())
        frac_gt_1e3 = float((W_act > 0.001 * G_MAX).float().mean().item())
        C_hid = P.C[self.V:].detach().cpu().numpy()
        c_q = {k: float(np.quantile(C_hid, q)) for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9), ("p99", 0.99))}

        # Passive P_short over a few held-out chunks
        v = self.rest_state(B)
        k = (K_MAX * torch.sigmoid(self.in_gain)).to(v.dtype)
        p_shorts = []
        for idx, (x, _) in enumerate(stream_batches(ids, B, L)):
            if idx >= n_chunks:
                break
            x = torch.from_numpy(x).to(dev)
            for t in range(x.shape[1]):
                I = F.one_hot(x[:, t], self.n).to(v.dtype) * k
                for _ in range(steps_per_char):
                    s = torch.sigmoid(torch.addcmul(P.b, P.a, v))
                    G = s @ P.W.T + P.g0
                    up, dn = G[:, self.V:self.n], G[:, self.n + self.V:]
                    ps = (V_S * V_S) * (up * dn) / (up + dn).clamp_min(1e-12)
                    p_shorts.append(float(ps.mean().item()))
                    v = self.gc.step(v, I, dt, P)
        return dict(
            mean_G=mean_G,
            frac_G_gt_1e2=frac_gt_1e2,
            frac_G_gt_1e3=frac_gt_1e3,
            C_quantiles_s=c_q,
            mean_P_short=float(np.mean(p_shorts)) if p_shorts else 0.0,
        )

    @torch.no_grad()
    def evaluate_logcap(self, ids, dev, steps_per_char, dt, B=64, L=50):
        P, _, _ = self.physical_logcap(state_dtype=torch.float32)
        k = (K_MAX * torch.sigmoid(self.in_gain)).to(torch.float32)
        beta = self.beta.to(torch.float32)
        v = self.rest_state(B)
        bits, n = 0.0, 0
        for x, y in stream_batches(ids, B, L):
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            total = 0.0
            for t in range(x.shape[1]):
                I = F.one_hot(x[:, t], self.n).to(v.dtype) * k
                for _ in range(steps_per_char):
                    v = self.gc.step(v, I, dt, P)
                total = total + F.cross_entropy(beta * v[:, -self.V:], y[:, t], reduction="sum")
            bits += (total / (x.numel() * math.log(2.0))).item() * x.numel()
            n += x.numel()
        return bits / n

    @torch.no_grad()
    def generate_logcap(self, vocab, prompt, n_chars=300, temperature=0.8, steps_per_char=4, dt=0.005, seed=42):
        dev = self.beta.device
        g = torch.Generator(device=dev).manual_seed(seed)
        v = self.rest_state(1)
        P, _, _ = self.physical_logcap(state_dtype=v.dtype)
        k = (K_MAX * torch.sigmoid(self.in_gain)).to(v.dtype)
        out = vocab.encode(prompt).tolist()
        n_prompt = len(out)
        for i in range(n_prompt + n_chars - 1):
            I = F.one_hot(torch.tensor([out[i]], device=dev), self.n).to(v.dtype) * k
            for _ in range(steps_per_char):
                v = self.gc.step(v, I, dt, P)
            if i >= n_prompt - 1:
                p = torch.softmax(self.beta.to(v.dtype) * v[:, -self.V:] / temperature, dim=-1)
                out.append(int(torch.multinomial(p, 1, generator=g)))
        return vocab.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="phase1a_2048_s42")
    ap.add_argument("--nodes", type=int, default=2048)
    ap.add_argument("--passes", type=float, default=3.0)
    ap.add_argument("--lr-2d", type=float, default=0.02)
    ap.add_argument("--lr-1d-ratio", type=float, default=0.25, help="1D physics LR = lr_2d * lr_1d_ratio (0.25 = 4x slower)")
    ap.add_argument("--l1-g", type=float, default=1.0, help="L1 penalty weight on mean physical conductance G")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    text = load_text(TEXT_PATH)
    train_text, held_text = split_text(text)
    vocab = Vocab.build(train_text, 64)
    train_ids = vocab.encode(train_text)
    held_ids = vocab.encode(held_text)[:300_000]
    floor = floor_bits(train_ids, held_ids, vocab.size)

    B, L = 256, 50
    steps = [2, 4]
    char_s = 0.020
    model = LogCapCircuitLM(vocab.size, a.nodes, seed=a.seed, device=dev)

    # Split parameter groups: 2D conductance matrices vs 1D bifurcation-sensitive physics params
    params_2d = [model.gc.w_up, model.gc.w_dn]
    params_1d = [model.gc.a, model.gc.b, model.gc.c, model.gc.w_bias, model.gc.w_leak, model.in_gain, model.beta]
    assert sum(p.numel() for p in params_2d) + sum(p.numel() for p in params_1d) == sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam([
        {"params": params_2d, "lr": a.lr_2d, "weight_decay": 0.0},
        {"params": params_1d, "lr": a.lr_2d * a.lr_1d_ratio, "weight_decay": 0.0},
    ])

    per_pass = n_batches(len(train_ids), B, L)
    planned = int(round(a.passes * per_pass))
    pick = np.random.default_rng(a.seed).integers(0, len(steps), planned + 1)

    diag0 = model.diagnostics(held_ids, dev)
    print(f"[{a.name}] {a.nodes} nodes, lr_2d={a.lr_2d}, lr_1d={a.lr_2d*a.lr_1d_ratio}, l1_g={a.l1_g}, planned={planned}", flush=True)
    print(f"  init diag: mean_G={diag0['mean_G']:.5f}, frac>1e-2={diag0['frac_G_gt_1e2']:.4f}, P_short={diag0['mean_P_short']:.4f}, C_p50={diag0['C_quantiles_s']['p50']*1000:.1f}ms", flush=True)

    history, recent, update = [], collections.deque(maxlen=50), 0
    seconds = 0.0
    clock = time.perf_counter()
    v = model.rest_state(B)

    def tick():
        nonlocal clock, seconds
        now = time.perf_counter()
        seconds += now - clock
        clock = now

    while update < planned:
        v = model.rest_state(B)
        for x, y in stream_batches(train_ids, B, L):
            mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, update / max(1, planned))))
            opt.param_groups[0]["lr"] = a.lr_2d * mult
            opt.param_groups[1]["lr"] = a.lr_2d * a.lr_1d_ratio * mult
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            S = steps[int(pick[update])]
            width = max(1, L * steps[0] // S)
            seen = 0.0
            for xs, ys in zip(x.split(width, dim=1), y.split(width, dim=1)):
                ce_bits, reg, v = model.chunk_loss_with_reg(xs, ys, v.detach(), S, char_s / S, l1_g=a.l1_g)
                loss = ce_bits + reg
                if not torch.isfinite(loss):
                    print("FAILED: non-finite loss", flush=True)
                    return 1
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                seen += ce_bits.item() * xs.numel()
            update += 1
            recent.append(seen / x.numel())
            if update % 100 == 0 or update == planned:
                tick()
                print(f"  update {update:5d}/{planned}  pass {update/per_pass:4.2f}  train {sum(recent)/len(recent):.3f} bpc  "
                      f"{update*B*L/max(seconds,1e-9):8,.0f} chars/s  {seconds/60:5.1f} min", flush=True)
            if update >= planned or update % per_pass == 0:
                break
        tick()
        held = model.evaluate_logcap(held_ids, dev, steps[-1], char_s / steps[-1])
        diag = model.diagnostics(held_ids, dev)
        clock = time.perf_counter()
        history.append(dict(passes=update / per_pass, updates=update, train_bits=sum(recent) / len(recent),
                            held_out_bits=held, seconds=seconds, diagnostics=diag))
        print(f"  after {update/per_pass:.2f} passes: held-out {held:.3f} bpc | mean_G={diag['mean_G']:.5f} "
              f"frac>1e-2={diag['frac_G_gt_1e2']:.4f} P_short={diag['mean_P_short']:.4f}", flush=True)

    by_steps = {str(S): model.evaluate_logcap(held_ids, dev, S, char_s / S) for S in (2, 4, 8)}
    step_delta = abs(by_steps["8"] - by_steps["4"])
    allowed = 0.1 * (floor["letter_pairs"] - by_steps["4"])
    sample = model.generate_logcap(vocab, "Once upon a time", 300, steps_per_char=4, dt=char_s / 4, seed=a.seed)
    out = dict(
        name=a.name,
        config=vars(a),
        floor=floor,
        locked_baseline_ref=dict(pilot_2048_bpc=1.381, pilot_2048_8step_delta=0.141, main_4096_s42_bpc=1.283, main_4096_s42_8step_delta=0.094),
        init_diagnostics=diag0,
        history=history,
        held_out_by_steps_per_char=by_steps,
        held_out_bits=by_steps["4"],
        held_out_bits_half_step=by_steps["8"],
        step_delta=step_delta,
        step_allowed=allowed,
        step_check_passed=step_delta <= allowed,
        seconds=seconds,
        chars_per_second=update * B * L / max(seconds, 1e-9),
        peak_GB=torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None,
        sample=sample,
    )
    out_path = ROOT / "runs" / f"{a.name}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE {a.name}: 2/4/8-step = {by_steps['2']:.3f} / {by_steps['4']:.3f} / {by_steps['8']:.3f} bpc "
          f"(delta {step_delta:.3f} vs allowed {allowed:.3f}, pass={out['step_check_passed']})", flush=True)
    print(f"Saved to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
