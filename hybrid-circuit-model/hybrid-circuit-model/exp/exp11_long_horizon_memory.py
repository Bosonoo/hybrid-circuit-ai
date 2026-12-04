"""Experiment 11 (exp11): Long-Horizon Needle-in-a-Haystack Memory Stress Test (100 -> 2,000 chars = 2s -> 40s!)

Directly tests whether our High-Z Sample-and-Hold Memory Organ (dedicated fp64 state) genuinely
retains specific user facts across hundreds to thousands of characters of real TinyStories distractor
English — AND tests zero-shot temporal extrapolation up to 2,000 chars (8x beyond training distance)!

Task:
  "Key: <COLOR> <ANIMAL>. <D chars of real TinyStories distractor text> Ask? <COLOR> <ANIMAL>."
  8 colors x 8 animals = 64 distinct keys (random chance = 1.56%!).

3-Way Ablation (exact parameter match, compact 384-node CMOS gpn=2 circuits for fast 10-min run):
  1. no_highz_fp32:   Fast (192, 3-45ms) + Slow (192, 40-500ms), normal g_tot, trained D in [40, 260]
  2. highz_fp64_long: Fast (128) + Slow (128) + High-Z Mem (128, C in [0.5, 10.0]s, dedicated fp64 state!),
                      trained on long BPTT windows D in [40, 260] (ckpt_seg=16)
  3. highz_fp64_short: Same High-Z (fp64) architecture, trained ONLY on short windows D in [10, 40]
                       (directly tests whether Modal pretraining needs long BPTT chunks to train High-Z write gates!)

Evaluates exact key recall accuracy at D = [40, 100, 300, 600, 1200, 2000] chars AND 4->8 step invariance!
Writes structured results to runs/exp11_long_horizon_memory.json.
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
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lang.chars import Vocab, load_text, split_text  # noqa: E402
from model.circuit import G_MAX, K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

DATA = ROOT.parents[2] / "data"
TEXT_PATH = DATA / "tinystories" / "TinyStories-valid.txt"
OUT_PATH = ROOT / "runs" / "exp11_long_horizon_memory.json"
_TINY = 1e-30

COLORS = ["red", "blue", "gold", "pink", "gray", "cyan", "lime", "plum"]
ANIMALS = ["fox", "cat", "dog", "owl", "bee", "elk", "ant", "bat"]


class MemoryProbeCMOSCircuit(nn.Module):
    """384-node CMOS (gpn=2) Parallel Circuit, either with or without a dedicated fp64 High-Z Memory Organ."""

    def __init__(self, vocab_size: int, use_highz: bool, use_fp64_mem: bool = True,
                 seed: int = 42, device: str = "cuda"):
        super().__init__()
        self.V = vocab_size
        self.use_highz = use_highz
        self.use_fp64_mem = use_fp64_mem and use_highz
        self.N = 256
        self.D = self.N * 2  # Complementary CMOS (+a rising, -a falling)
        self.cap_min = 0.002
        self.cap_max = 10.0 if use_highz else 0.35
        self._log_span = math.log(self.cap_max / self.cap_min)

        g = torch.Generator(device=device).manual_seed(seed)
        N, D, V = self.N, self.D, vocab_size

        mask = torch.zeros(N, D, device=device, dtype=torch.float32)

        def allow(r0, r1, c0, c1):
            mask[r0:r1, c0:c1] = 1.0
            mask[r0:r1, N + c0:N + c1] = 1.0

        if use_highz:
            self.f_end, self.s_end = 112, 160
            self.m_start, self.m_end = 160, N - V  # 32 High-Z fp64 memory capacitors (= 64 window gates!)
            bw = 32
            allow(V, self.m_end, 0, V)
            allow(V, self.f_end, V, self.f_end)
            allow(self.f_end, self.s_end, self.f_end, self.s_end)
            allow(self.f_end, self.s_end, V, V + bw)
            allow(V, self.f_end, self.f_end, self.f_end + bw)
            allow(self.m_start, self.m_end, self.m_start, self.m_end)
            allow(self.m_start, self.m_end, V, V + bw)
            allow(self.m_start, self.m_end, self.f_end, self.f_end + bw)
            allow(V, self.s_end, self.m_start, self.m_end)
            mask[N - V:, :] = 1.0
        else:
            self.f_end, self.s_end = 128, N - V
            self.m_start, self.m_end = N - V, N - V
            bw = 48
            allow(V, self.s_end, 0, V)
            allow(V, self.f_end, V, self.f_end)
            allow(self.f_end, self.s_end, self.f_end, self.s_end)
            allow(self.f_end, self.s_end, V, V + bw)
            allow(V, self.f_end, self.f_end, self.f_end + bw)
            mask[N - V:, :] = 1.0

        self.register_buffer("mask", mask)
        fan_in = mask.sum(dim=1).clamp_min(1.0)
        target_p = (1.0 / (0.3 * fan_in)).clamp(1e-5, 0.5)
        row_mean = torch.log(target_p / (1.0 - target_p)).unsqueeze(1)
        wu = row_mean + torch.randn(N, D, generator=g, device=device, dtype=torch.float32)
        wd = row_mean + torch.randn(N, D, generator=g, device=device, dtype=torch.float32)
        if use_highz:
            # Moderate High-Z isolation (-1.8, NOT -4.0 so write gradients stay healthy at step 1!)
            wu[self.m_start:self.m_end] -= 1.8
            wd[self.m_start:self.m_end] -= 1.8
        wu[:, :V] = _logit(0.35) + torch.randn(N, V, generator=g, device=device, dtype=torch.float32)
        wd[:, :V] = _logit(0.35) + torch.randn(N, V, generator=g, device=device, dtype=torch.float32)
        if use_highz:
            wu[self.m_start:self.m_end, :V] -= 1.8
            wd[self.m_start:self.m_end, :V] -= 1.8
        self.w_up = nn.Parameter(wu)
        self.w_dn = nn.Parameter(wd)

        r1 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        r2 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        r3 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        r4 = torch.rand(N, generator=g, device=device, dtype=torch.float64)
        gp = 6.0 + 6.0 * r1
        gn = -(6.0 + 6.0 * r3)
        self.a = nn.Parameter(torch.cat([gp, gn]))
        self.b = nn.Parameter(torch.cat([-gp * (0.45 + 0.33 * r2), -gn * (0.22 + 0.33 * r4)]))

        wb = torch.full((N,), _logit(0.02), device=device, dtype=torch.float64)
        wl = torch.full((N,), _logit(0.02), device=device, dtype=torch.float64)
        if use_highz:
            wb[self.m_start:self.m_end] = -12.0  # passive leak < 1e-5 -> tau_leak > 100,000 s!
            wl[self.m_start:self.m_end] = -12.0
        self.w_bias = nn.Parameter(wb)
        self.w_leak = nn.Parameter(wl)

        C_t = torch.empty(N, device=device, dtype=torch.float64)
        C_t[:V] = 0.0025
        u_f = torch.rand(self.f_end - V, generator=g, device=device, dtype=torch.float64)
        C_t[V:self.f_end] = torch.exp(math.log(0.003) + u_f * math.log(0.045 / 0.003))
        u_s = torch.rand(self.s_end - self.f_end, generator=g, device=device, dtype=torch.float64)
        C_t[self.f_end:self.s_end] = torch.exp(math.log(0.040) + u_s * math.log(0.450 / 0.040))
        if use_highz:
            u_m = torch.rand(self.m_end - self.m_start, generator=g, device=device, dtype=torch.float64)
            C_t[self.m_start:self.m_end] = torch.exp(math.log(1.0) + u_m * math.log(9.0 / 1.0))
        C_t[-V:] = 0.012
        u = (torch.log(C_t.clamp(self.cap_min * 1.02, self.cap_max * 0.98) / self.cap_min) / self._log_span).clamp(1e-5, 1.0 - 1e-5)
        self.c = nn.Parameter(torch.log(u / (1.0 - u)))

        self.in_gain = nn.Parameter(torch.tensor(_logit(0.5 / K_MAX), dtype=torch.float64, device=device))
        self.beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float64, device=device))

    def _phys(self):
        Wu = (G_MAX * torch.sigmoid(self.w_up)) * self.mask
        Wd = (G_MAX * torch.sigmoid(self.w_dn)) * self.mask
        W = torch.cat([Wu, Wd], dim=0)
        C64 = self.cap_min * torch.exp(torch.sigmoid(self.c) * self._log_span)
        up0 = G_MAX * torch.sigmoid(self.w_bias)
        dn0 = G_MAX * torch.sigmoid(self.w_leak)
        g0 = torch.cat([up0, dn0]).to(torch.float32)
        negC32 = (-1.0 / C64).to(torch.float32)
        negC_m64 = (-1.0 / C64[self.m_start:self.m_end]) if self.use_fp64_mem else None
        return (W, self.a.to(torch.float32), self.b.to(torch.float32), g0, negC32, negC_m64,
                (K_MAX * torch.sigmoid(self.in_gain)).to(torch.float32), self.beta.to(torch.float32))

    def _one_pass(self, v, vm64, vg, W, a, b, g0, negC32, negC_m64, I, dt):
        s = torch.sigmoid(torch.addcmul(b, a, vg.repeat(1, 2)))
        G = s @ W.T + g0
        up = G[:, :self.N]
        tot = (up + G[:, self.N:]).clamp_min(_TINY)
        v_nxt = torch.addcmul(v, torch.expm1(tot * (negC32 * dt)), (up + I) / tot - v, value=-1.0)
        if self.use_fp64_mem:
            m0, m1 = self.m_start, self.m_end
            up_m = up[:, m0:m1].to(torch.float64)
            tot_m = tot[:, m0:m1].to(torch.float64).clamp_min(_TINY)
            I_m = I[:, m0:m1].to(torch.float64)
            vm64_nxt = torch.addcmul(vm64, torch.expm1(tot_m * (negC_m64 * dt)), (up_m + I_m) / tot_m - vm64, value=-1.0)
            v_nxt = v_nxt.clone()
            v_nxt[:, m0:m1] = vm64_nxt.to(torch.float32)
            return v_nxt, vm64_nxt
        return v_nxt, vm64

    def forward_loss(self, x_ids, y_ids, loss_mask, steps_per_char: int = 2, char_s: float = 0.020, ckpt_seg: int = 16):
        B, T = x_ids.shape
        dev = x_ids.device
        W, a, b, g0, negC32, negC_m64, k_in, beta = self._phys()
        k_exp = k_in.expand(B, 1)
        dt = char_s / steps_per_char

        v = torch.full((B, self.N), 0.5, device=dev)
        v[:, :self.V] = 0.0
        vm64 = torch.full((B, max(1, self.m_end - self.m_start)), 0.5, device=dev, dtype=torch.float64)

        total = torch.zeros((), device=dev)
        for t0 in range(0, T, ckpt_seg):
            t1 = min(T, t0 + ckpt_seg)
            xs, ys, ms = x_ids[:, t0:t1], y_ids[:, t0:t1], loss_mask[:, t0:t1]

            def run_seg(v_in, vm_in, _xs, _ys, _ms, _W, _a, _b, _g0, _negC32, _k, _beta):
                vv, vvm = v_in, vm_in
                acc = torch.zeros((), device=dev)
                for j in range(_xs.shape[1]):
                    I = torch.zeros_like(vv)
                    I.scatter_(1, _xs[:, j:j + 1], _k)
                    for _ in range(steps_per_char):
                        v_mid, _ = self._one_pass(vv, vvm, vv, _W, _a, _b, _g0, _negC32, negC_m64, I, 0.5 * dt)
                        vv, vvm = self._one_pass(vv, vvm, v_mid, _W, _a, _b, _g0, _negC32, negC_m64, I, dt)
                    m_j = _ms[:, j]
                    if m_j.any():
                        per = F.cross_entropy(_beta * vv[:, -self.V:], _ys[:, j], reduction="none")
                        acc = acc + (per * m_j).sum()
                return vv, vvm, acc

            v, vm64, seg_loss = checkpoint(
                run_seg, v, vm64, xs, ys, ms, W, a, b, g0, negC32, k_exp, beta,
                use_reentrant=False,
            )
            total = total + seg_loss
        return total / loss_mask.sum().clamp_min(1.0)

    @torch.no_grad()
    def eval_recall(self, vocab: Vocab, distractor_pool: str, dist_chars: int, n_trials: int = 64,
                    steps_per_char: int = 4, char_s: float = 0.020, seed: int = 999) -> dict:
        dev = self.beta.device
        rng = np.random.default_rng(seed + dist_chars)
        W, a, b, g0, negC32, negC_m64, k_in, beta = self._phys()
        dt = char_s / steps_per_char

        # Build batch of n_trials prompts of identical length!
        prompts, targets = [], []
        max_off = len(distractor_pool) - dist_chars - 10
        for _ in range(n_trials):
            col = COLORS[int(rng.integers(0, len(COLORS)))]
            ani = ANIMALS[int(rng.integers(0, len(ANIMALS)))]
            off = int(rng.integers(0, max_off))
            dist = distractor_pool[off:off + dist_chars].replace("\n", " ")
            prompts.append(f"Key: {col} {ani}. {dist} Ask? ")
            targets.append(f"{col} {ani}.")

        # Pad prompts to same length from the right (all equal length because color=3-4 chars, handle cleanly!)
        enc_p = [vocab.encode(p).tolist() for p in prompts]
        max_p = max(len(e) for e in enc_p)
        # Left-pad with spaces before "Key:" so all "Ask? " finish at the EXACT same step!
        sp = vocab.encode(" ").tolist()[0]
        X_p = torch.tensor([[sp] * (max_p - len(e)) + e for e in enc_p], dtype=torch.long, device=dev)

        B = n_trials
        v = torch.full((B, self.N), 0.5, device=dev)
        v[:, :self.V] = 0.0
        vm64 = torch.full((B, max(1, self.m_end - self.m_start)), 0.5, device=dev, dtype=torch.float64)
        k_exp = k_in.expand(B, 1)

        for t in range(max_p):
            I = torch.zeros_like(v)
            I.scatter_(1, X_p[:, t:t + 1], k_exp)
            for _ in range(steps_per_char):
                v_mid, _ = self._one_pass(v, vm64, v, W, a, b, g0, negC32, negC_m64, I, 0.5 * dt)
                v, vm64 = self._one_pass(v, vm64, v_mid, W, a, b, g0, negC32, negC_m64, I, dt)

        # Autoregressively generate 10 chars (enough for "<color> <animal>.")
        gen_ids = [[] for _ in range(B)]
        cur = torch.argmax(beta * v[:, -self.V:], dim=-1)
        for _ in range(10):
            for i in range(B):
                gen_ids[i].append(int(cur[i].item()))
            I = torch.zeros_like(v)
            I.scatter_(1, cur.unsqueeze(1), k_exp)
            for _ in range(steps_per_char):
                v_mid, _ = self._one_pass(v, vm64, v, W, a, b, g0, negC32, negC_m64, I, 0.5 * dt)
                v, vm64 = self._one_pass(v, vm64, v_mid, W, a, b, g0, negC32, negC_m64, I, dt)
            cur = torch.argmax(beta * v[:, -self.V:], dim=-1)

        exact, col_ok, ani_ok = 0, 0, 0
        samples = []
        for i in range(B):
            pred = vocab.decode(gen_ids[i]).split(".")[0] + "."
            tgt = targets[i]
            if pred == tgt:
                exact += 1
            p_parts = pred.replace(".", "").split()
            t_parts = tgt.replace(".", "").split()
            if len(p_parts) >= 1 and p_parts[0] == t_parts[0]:
                col_ok += 1
            if len(p_parts) >= 2 and p_parts[1] == t_parts[1]:
                ani_ok += 1
            if i < 3:
                samples.append(dict(target=tgt, pred=pred))
        return dict(exact_acc=round(exact / B, 4), color_acc=round(col_ok / B, 4),
                    animal_acc=round(ani_ok / B, 4), samples=samples)


def run_variant(name: str, use_highz: bool, use_fp64: bool, d_min: int, d_max: int,
                vocab: Vocab, train_pool: str, held_pool: str, dev: str, steps: int = 540) -> dict:
    print(f"\n=== [{name}] use_highz={use_highz} fp64={use_fp64} train_D=[{d_min}, {d_max}] ===", flush=True)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = MemoryProbeCMOSCircuit(vocab.size, use_highz=use_highz, use_fp64_mem=use_fp64, seed=42, device=dev)
    opt = torch.optim.Adam([
        {"params": [model.w_up, model.w_dn], "lr": 0.02},
        {"params": [model.a, model.b, model.c], "lr": 0.01},
        {"params": [model.w_bias, model.w_leak, model.in_gain, model.beta], "lr": 0.02},
    ])

    sp = vocab.encode(" ").tolist()[0]
    t0 = time.perf_counter()
    B = 48
    max_off = len(train_pool) - max(d_max, 50) - 20
    # 2-stage short-to-long latency curriculum:
    # Stage 1 (steps 1..180): D in [0, 8] -> learn to write & recall the exact 64 keys cleanly!
    # Stage 2 (steps 181..steps): stretch D smoothly from [8, d_max] -> High-Z gates learn to isolate during distractors!
    for st in range(1, steps + 1):
        if st <= 180:
            dist_len = int(rng.integers(0, 9))
        else:
            frac = (st - 180) / max(1, steps - 180)
            cur_max = int(10 + (d_max - 10) * min(1.0, frac * 1.25))
            dist_len = int(rng.integers(max(0, d_min), max(d_min + 1, cur_max + 1)))
        seqs, p_lens = [], []
        for _ in range(B):
            col = COLORS[int(rng.integers(0, len(COLORS)))]
            ani = ANIMALS[int(rng.integers(0, len(ANIMALS)))]
            off = int(rng.integers(0, max_off))
            dist = train_pool[off:off + dist_len].replace("\n", " ")
            pr = f"Key: {col} {ani}. {dist} Ask? "
            ans = f"{col} {ani}."
            p_ids = vocab.encode(pr).tolist()
            a_ids = vocab.encode(ans).tolist()
            seqs.append((p_ids, a_ids))
            p_lens.append(len(p_ids) + len(a_ids))

        T = max(p_lens) - 1
        X = np.full((B, T), sp, dtype=np.int64)
        Y = np.full((B, T), sp, dtype=np.int64)
        M = np.zeros((B, T), dtype=np.float32)
        for i, (p_ids, a_ids) in enumerate(seqs):
            full = p_ids + a_ids
            L = len(full) - 1
            X[i, :L] = full[:-1]
            Y[i, :L] = full[1:]
            M[i, len(p_ids) - 1:L] = 1.0

        opt.zero_grad(set_to_none=True)
        s_char = 2 if (st % 4 != 0) else 4
        loss = model.forward_loss(torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev),
                                  torch.from_numpy(M).to(dev), steps_per_char=s_char, ckpt_seg=16)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 90 == 0 or st == steps:
            print(f"  [{name}] step {st:3d}/{steps} D={dist_len:3d} loss={loss.item():.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # Evaluate across 0 -> 40 -> 100 -> 300 -> 600 -> 1200 -> 2000 chars (zero-shot up to 40 SECONDS!!)
    recall_by_dist = {}
    for d in (0, 40, 100, 300, 600, 1200, 2000):
        r4 = model.eval_recall(vocab, held_pool, d, n_trials=64, steps_per_char=4)
        recall_by_dist[str(d)] = r4
        print(f"  [{name}] D={d:4d} chars ({d*0.02:4.1f}s): exact={r4['exact_acc']*100:5.1f}% "
              f"(color={r4['color_acc']*100:5.1f}%, animal={r4['animal_acc']*100:5.1f}%)", flush=True)

    r8_300 = model.eval_recall(vocab, held_pool, 300, n_trials=64, steps_per_char=8)
    return dict(
        name=name, use_highz=use_highz, use_fp64=use_fp64, train_D=[d_min, d_max],
        train_seconds=round(time.perf_counter() - t0, 1),
        recall_by_dist_4step=recall_by_dist,
        recall_D300_8step=r8_300,
    )


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    text = load_text(TEXT_PATH)
    train_text, held_text = split_text(text)
    vocab = Vocab.build(train_text, 64)
    train_pool = train_text[:500_000]
    held_pool = held_text[:300_000]

    t_all = time.perf_counter()
    results = {
        "no_highz_long": run_variant("no_highz_long", False, False, 10, 220, vocab, train_pool, held_pool, dev, steps=450),
        "highz_fp64_long": run_variant("highz_fp64_long", True, True, 10, 220, vocab, train_pool, held_pool, dev, steps=450),
        "highz_fp64_short_bptt": run_variant("highz_fp64_short_bptt", True, True, 0, 25, vocab, train_pool, held_pool, dev, steps=450),
    }
    report = dict(
        device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        chance_exact_acc=round(1.0 / (len(COLORS) * len(ANIMALS)), 4),
        variants=results,
        total_seconds=round(time.perf_counter() - t_all, 1),
    )
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== EXP11 LONG-HORIZON MEMORY COMPLETE ({report['total_seconds']}s) -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
