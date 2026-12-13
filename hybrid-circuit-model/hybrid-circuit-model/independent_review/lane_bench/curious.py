"""E3: Choosing what to practise — learning-progress (CURIOUS) boredom drive (12 Dec 2026; pass_marks_curious.txt).
Imports lane_bench.py unchanged. Runs on CPU (zero CUDA contact).

Usage (from lane_bench/):
  python -I -B -u curious.py selftest
  python -I -B -u curious.py run --chooser LP --seed 1
  python -I -B -u curious.py digest
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402

OUT = HERE / "results" / "curious"
N_GOALS = 6
GOAL_NAMES = ["e6_reach", "e7_named", "e2_labelled", "e3_dials4x4", "e6_drift", "impossible"]


class DriftingPointerTask:
    """Goal 4: PointerTask whose goal coordinate is rotated/shifted every 500 updates, testing re-learning."""

    def __init__(self, dev):
        self.base = lb.PointerTask(named=False, dev=dev)
        self.dev = dev
        self.phase = 0

    def set_step(self, u):
        self.phase = (u // 500) % 4

    def _transform(self, p):
        G1 = self.base.G - 1.0
        if self.phase == 0:
            return p
        if self.phase == 1:
            return torch.stack([G1 - p[:, 0], p[:, 1]], 1)
        if self.phase == 2:
            return torch.stack([p[:, 0], G1 - p[:, 1]], 1)
        return torch.stack([G1 - p[:, 1], p[:, 0]], 1)

    def sample(self, B, gen):
        b = self.base.sample(B, gen, held=False)
        b["true_goal"] = self._transform(b["goal"])
        return b

    def loss_and_score(self, net, b, goal_idx, eval_only=False):
        B = b["start"].shape[0]
        p = b["start"]
        st = net.start(B)
        path = []
        g_oh = F.one_hot(torch.full((B,), goal_idx, dtype=torch.long, device=self.dev), N_GOALS).float()
        for _ in range(self.base.T):
            pix = torch.cat([b["img"], lb.render(p, 0.7, self.base.G)], 1)  # 128
            x = torch.zeros(B, net.n_in, device=self.dev)
            x[:, :N_GOALS] = g_oh
            x[:, N_GOALS:N_GOALS + 128] = pix
            st = net.beat(st, x, 1)
            d = net.to_dials(net.out(st)[:, :2])
            p = (p + self.base.vmax * (2.0 * d - 1.0)).clamp(0.0, self.base.G - 1.0)
            path.append(p)
        path = torch.stack(path, 1)
        if eval_only:
            dist = ((path[:, -1] - b["true_goal"]) ** 2).sum(1).sqrt()
            return 100.0 * float((dist <= self.base.radius).float().mean())
        d2 = ((path - b["true_goal"][:, None, :]) ** 2).sum(-1)
        w = torch.linspace(0.25, 1.0, self.base.T, device=self.dev)
        return (d2 * w).mean() / 10.0


class ImpossiblePointerTask:
    """Goal 5: Random unshown target — completely unlearnable noise floor."""

    def __init__(self, dev):
        self.base = lb.PointerTask(named=False, dev=dev)
        self.dev = dev

    def sample(self, B, gen):
        start = torch.rand(B, 2, generator=gen, device=self.dev) * (self.base.G - 1)
        hidden_goal = torch.rand(B, 2, generator=gen, device=self.dev) * (self.base.G - 1)
        noise_img = torch.rand(B, self.base.G * self.base.G, generator=gen, device=self.dev) * 0.2
        return dict(start=start, goal=hidden_goal, img=noise_img)

    def loss_and_score(self, net, b, goal_idx, eval_only=False):
        B = b["start"].shape[0]
        p = b["start"]
        st = net.start(B)
        path = []
        g_oh = F.one_hot(torch.full((B,), goal_idx, dtype=torch.long, device=self.dev), N_GOALS).float()
        for _ in range(self.base.T):
            pix = torch.cat([b["img"], lb.render(p, 0.7, self.base.G)], 1)
            x = torch.zeros(B, net.n_in, device=self.dev)
            x[:, :N_GOALS] = g_oh
            x[:, N_GOALS:N_GOALS + 128] = pix
            st = net.beat(st, x, 1)
            d = net.to_dials(net.out(st)[:, :2])
            p = (p + self.base.vmax * (2.0 * d - 1.0)).clamp(0.0, self.base.G - 1.0)
            path.append(p)
        path = torch.stack(path, 1)
        if eval_only:
            dist = ((path[:, -1] - b["goal"]) ** 2).sum(1).sqrt()
            return 100.0 * float((dist <= self.base.radius).float().mean())
        d2 = ((path - b["goal"][:, None, :]) ** 2).sum(-1)
        w = torch.linspace(0.25, 1.0, self.base.T, device=self.dev)
        return (d2 * w).mean() / 10.0


class MultiGoalSuite:
    """Shared input/output layout for all 6 goals on one GRUNet(n_in, 256, n_out)."""

    def __init__(self, dev):
        self.dev = dev
        self.t0 = lb.PointerTask(named=False, dev=dev)                                        # 128 in, 2 out
        self.t1 = lb.PointerTask(named=True, dev=dev)                                         # 130 in, 2 out
        self.t2 = lb.CopyTask(8, (2, 3), dev, enc="labelled", out="labelled", mark_len=3)     # 9 in, 8 out
        self.t3 = lb.CopyTask(16, (2, 3), dev, enc="labelled", out="dials", mark_len=3)       # 17 in, 2 out
        self.t4 = DriftingPointerTask(dev)                                                     # 128 in, 2 out
        self.t5 = ImpossiblePointerTask(dev)                                                   # 128 in, 2 out
        # Unified layout:
        #   in:  [0..5] goal one-hot (6)
        #        [6..135] pointer pixels+text (130)
        #        [136..152] word lanes (17)
        #   out: [0..1] pointer/dial outputs (2)
        #        [2..9] word labelled outputs (8)
        self.n_in = N_GOALS + 130 + 17
        self.n_out = 2 + 8

    def _run_pointer(self, net, task, b, goal_idx, eval_only=False):
        B = b["start"].shape[0]
        p = b["start"]
        st = net.start(B)
        path = []
        g_oh = F.one_hot(torch.full((B,), goal_idx, dtype=torch.long, device=self.dev), N_GOALS).float()
        for t in range(task.T):
            parts = [b["img"], lb.render(p, 0.7, task.G)]
            if task.named:
                parts.append(b["text"][:, t])
            pix = torch.cat(parts, 1)
            x = torch.zeros(B, self.n_in, device=self.dev)
            x[:, :N_GOALS] = g_oh
            x[:, N_GOALS:N_GOALS + pix.shape[1]] = pix
            st = net.beat(st, x, 1)
            d = net.to_dials(net.out(st)[:, :2])
            p = (p + task.vmax * (2.0 * d - 1.0)).clamp(0.0, task.G - 1.0)
            path.append(p)
        path = torch.stack(path, 1)
        if eval_only:
            out, _ = task.judge(b, path[:, -1])
            return float(out["on_named_target_pct" if task.named else "on_target_pct"])
        d2 = ((path - b["goal"][:, None, :]) ** 2).sum(-1)
        w = torch.linspace(0.25, 1.0, task.T, device=self.dev)
        return (d2 * w).mean() / 10.0

    def _run_word(self, net, task, b, goal_idx, out_lo, out_hi, eval_only=False):
        B, T, _, D = b["x"].shape
        st = net.start(B)
        g_oh = F.one_hot(torch.full((B,), goal_idx, dtype=torch.long, device=self.dev), N_GOALS).float()
        outs = []
        for t in range(T):
            x = torch.zeros(B, self.n_in, device=self.dev)
            x[:, :N_GOALS] = g_oh
            x[:, N_GOALS + 130:N_GOALS + 130 + D] = b["x"][:, t, 0]
            st = net.beat(st, x, 1)
            outs.append(net.out(st)[:, out_lo:out_hi])
        raw = torch.stack(outs, 1)
        if eval_only:
            ok, right, asked, _ = task.score(net, raw, b)
            return 100.0 * (right / max(1, asked) if task.out == "dials" else float(ok.float().mean()))
        return task.loss(net, raw, b)

    def train_loss(self, net, goal_idx, B, gen, step_u):
        self.t4.set_step(step_u)
        if goal_idx == 0:
            return self._run_pointer(net, self.t0, self.t0.sample(B, gen, held=False), 0, False)
        if goal_idx == 1:
            return self._run_pointer(net, self.t1, self.t1.sample(B, gen, held=False), 1, False)
        if goal_idx == 2:
            return self._run_word(net, self.t2, self.t2.batch(B, gen, self.t2.lens, held=False), 2, 2, 10, False)
        if goal_idx == 3:
            return self._run_word(net, self.t3, self.t3.batch(B, gen, self.t3.lens, held=False), 3, 0, 2, False)
        if goal_idx == 4:
            return self.t4.loss_and_score(net, self.t4.sample(B, gen), 4, False)
        return self.t5.loss_and_score(net, self.t5.sample(B, gen), 5, False)

    @torch.no_grad()
    def eval_all(self, net, step_u, n=256):
        self.t4.set_step(step_u)
        scores = []
        g0 = torch.Generator(device=self.dev).manual_seed(70000)
        scores.append(round(self._run_pointer(net, self.t0, self.t0.sample(n, g0, held=False), 0, True), 2))
        g1 = torch.Generator(device=self.dev).manual_seed(70001)
        scores.append(round(self._run_pointer(net, self.t1, self.t1.sample(n, g1, held=False), 1, True), 2))
        g2 = torch.Generator(device=self.dev).manual_seed(70002)
        scores.append(round(self._run_word(net, self.t2, self.t2.batch(n, g2, [3], held=True), 2, 2, 10, True), 2))
        g3 = torch.Generator(device=self.dev).manual_seed(70003)
        scores.append(round(self._run_word(net, self.t3, self.t3.batch(n, g3, [3], held=True), 3, 0, 2, True), 2))
        g4 = torch.Generator(device=self.dev).manual_seed(70004)
        scores.append(round(self.t4.loss_and_score(net, self.t4.sample(n, g4), 4, True), 2))
        g5 = torch.Generator(device=self.dev).manual_seed(70005)
        scores.append(round(self.t5.loss_and_score(net, self.t5.sample(n, g5), 5, True), 2))
        return scores


def run_chooser(chooser, seed, updates=6000, block=100, B=64):
    dev = "cpu"
    suite = MultiGoalSuite(dev)
    net = lb.GRUNet(suite.n_in, 256, suite.n_out, seed, dev)
    net.n_in = suite.n_in
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    gen = torch.Generator(device=dev).manual_seed(3000 + seed)
    rng = np.random.default_rng(4000 + seed)

    n_blocks = updates // block
    score_hist = [suite.eval_all(net, 0)]
    picks = []
    diary = []
    t0 = time.perf_counter()

    for blk in range(n_blocks):
        cur = score_hist[-1]
        if blk < N_GOALS:
            # Warm-up: sample each goal once in first 6 blocks so LP has initial baselines
            g = blk
            reason = "initial_probe"
        elif chooser == "U":
            g = int(rng.integers(N_GOALS))
            reason = "uniform"
        elif chooser == "HF":
            g = int(np.argmin(cur))
            reason = f"lowest({cur[g]:.1f})"
        else:  # LP
            if rng.random() < 0.20:
                g = int(rng.integers(N_GOALS))
                reason = "explore_20pct"
            else:
                past = score_hist[max(0, len(score_hist) - 6)]  # 5 blocks ago
                lp = [abs(cur[i] - past[i]) for i in range(N_GOALS)]
                mx = max(lp)
                ties = [i for i, v in enumerate(lp) if abs(v - mx) < 1e-6]
                g = int(rng.choice(ties))
                reason = f"lp={mx:.1f}"
        picks.append(g)
        losses = []
        for k in range(block):
            u = blk * block + k
            opt.zero_grad(set_to_none=True)
            loss = suite.train_loss(net, g, B, gen, u)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sc = suite.eval_all(net, (blk + 1) * block)
        score_hist.append(sc)
        diary.append(dict(block=blk, upd=(blk + 1) * block, goal=GOAL_NAMES[g], goal_idx=g,
                          reason=reason, loss=round(float(np.mean(losses)), 4),
                          scores=sc, mean_learnable=round(float(np.mean(sc[:5])), 2)))
        if (blk + 1) % 10 == 0:
            print(f"[curious {chooser} s{seed}] blk {blk+1:2d}/{n_blocks} picked={GOAL_NAMES[g]:11s} "
                  f"mean5={np.mean(sc[:5]):5.1f}% scores={sc} ({time.perf_counter()-t0:.0f}s)", flush=True)

    final_sc = suite.eval_all(net, updates, n=512)
    after1k = picks[10:]
    imp_pct = round(100.0 * sum(1 for p in after1k if p == 5) / max(1, len(after1k)), 2)
    counts = {GOAL_NAMES[i]: int(sum(1 for p in picks if p == i)) for i in range(N_GOALS)}
    counts_after1k = {GOAL_NAMES[i]: int(sum(1 for p in after1k if p == i)) for i in range(N_GOALS)}
    # Check drift return: blocks right after shifts (u=500,1000,...,5500 -> blk 5,10,15,...)
    drift_returns = sum(1 for b0 in range(10, n_blocks - 2, 5) if 4 in picks[b0:b0 + 3])
    res = dict(
        chooser=chooser, seed=seed, updates=updates, block=block, seconds=round(time.perf_counter() - t0, 1),
        final_scores={GOAL_NAMES[i]: final_sc[i] for i in range(N_GOALS)},
        final_mean_learnable=round(float(np.mean(final_sc[:5])), 2),
        impossible_blocks_after_1k_pct=imp_pct,
        block_counts=counts, block_counts_after_1k=counts_after1k,
        drift_returns_within_3blk=drift_returns,
        diary=diary,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"curious_{chooser}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"DONE curious {chooser} s{seed}: mean5={res['final_mean_learnable']}% "
          f"imp_after1k={imp_pct}% drift_ret={drift_returns} ({res['seconds']}s)", flush=True)
    return res


def digest():
    print("=== E3 CURIOUS DIGEST ===")
    by_c = {}
    for c in ("LP", "U", "HF"):
        rows = []
        for s in (1, 2, 3):
            p = OUT / f"curious_{c}_s{s}.json"
            if p.exists():
                rows.append(json.loads(p.read_text(encoding="utf-8")))
        by_c[c] = rows
        for r in rows:
            print(f"  {c:2s} s{r['seed']}: mean5={r['final_mean_learnable']:5.2f}%  "
                  f"imp_after1k={r['impossible_blocks_after_1k_pct']:5.1f}%  "
                  f"drift_ret={r['drift_returns_within_3blk']}  scores={list(r['final_scores'].values())}")
    if len(by_c["LP"]) == 3 and len(by_c["U"]) == 3:
        lp1 = all(by_c["LP"][i]["final_mean_learnable"] >= by_c["U"][i]["final_mean_learnable"] + 5.0 for i in range(3))
        lp2 = all(by_c["LP"][i]["impossible_blocks_after_1k_pct"] <= 10.0 for i in range(3))
        print(f"  LP1 (LP >= U + 5 pts, all 3 seeds): {'PASS' if lp1 else 'FAIL'}")
        print(f"  LP2 (LP <= 10% impossible after 1k, all 3 seeds): {'PASS' if lp2 else 'FAIL'}")


def selftest():
    print("=== curious.py selftest ===", flush=True)
    suite = MultiGoalSuite("cpu")
    net = lb.GRUNet(suite.n_in, 64, suite.n_out, 1, "cpu")
    net.n_in = suite.n_in
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    gen = torch.Generator(device="cpu").manual_seed(1)
    for g in range(N_GOALS):
        loss = suite.train_loss(net, g, 16, gen, 0)
        assert torch.isfinite(loss), f"non-finite loss on goal {g}"
        opt.zero_grad(); loss.backward(); opt.step()
    sc0 = suite.eval_all(net, 0, n=32)
    sc1 = suite.eval_all(net, 500, n=32)
    assert len(sc0) == 6 and len(sc1) == 6
    print(f"  all 6 goals finite loss & eval ok: phase0={sc0} phase1={sc1}", flush=True)
    print("ALL PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "run", "digest"])
    ap.add_argument("--chooser", choices=["LP", "U", "HF"], default="LP")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=6000)
    o = ap.parse_args()
    if o.cmd == "selftest":
        selftest()
    elif o.cmd == "digest":
        digest()
    else:
        run_chooser(o.chooser, o.seed, updates=o.updates)


if __name__ == "__main__":
    main()
