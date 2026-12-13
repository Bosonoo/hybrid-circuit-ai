"""V11: learning dark mode without forgetting, four ways (13-14 December 2026).
The owner's density-map idea (Stateful_Local_AI.docx): parts of a network that carry established knowledge become
dense and hard to change, the rest stays fluid. Here it is tested as continual learning on the eye.
Marks and predictions, written before this script existed: pass_marks_v11_dark_mode.txt.

Skill A (old): Y8's screens, dark targets (0.05) on mid-grey (0.5), as V9r's PFR networks learned them.
Skill B (new): dark mode, as the screen bridge found missing (results/screen_bridge): the same layouts recoloured,
background 0.12, windows 0.02-0.40 (Y8's 0.2-0.8 mapped linearly), targets bright (0.80), the pointer white (0.95).
Start: V9r's PFR networks, seeds 1 and 2. 800 updates of 32 streams x 512 ticks, learning rate 3e-4 on Y8's cosine
schedule, mixed screen timing, the network driving 80% (V9r's recipe). Four arms:
  plain  : every stream in dark mode.
  weight : as plain, but every weight's step is scaled by 1 / (1 + K D), with D its importance to skill A (the
           diagonal Fisher of skill A's loss, scaled to a mean of 1) and K = 10: a per-weight density map.
  clump  : as weight, but every weight of a hidden unit (its three gates' input and recurrent rows and biases), or of
           an output row, shares the unit's mean importance: density gathered into units. Melting: every 100 updates,
           if dark-mode move accuracy rose by less than 1 point and is under 92%, the 10% of units with the largest
           recent dark-mode gradients have their density halved.
  replay : half the streams in dark mode, half on skill A's screens, no density.
Tests: V9r's bench (bench seeds 9-11, 600 streams, on time, move read as trained) on skill A's screens ("grey") and on
dark-mode screens ("dark"), for each arm and for the starting networks ("base").

usage (from lane_bench/):
  python -I -B -u vision_eye_dark.py check
  python -I -B -u vision_eye_dark.py train --arm plain|weight|clump|replay --seed 1 [--updates 800]
  python -I -B -u vision_eye_dark.py test --arm base|plain|weight|clump|replay --seed 1
  python -I -B -u vision_eye_dark.py digest
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_eye as ve  # noqa: E402
import vision_eye_eval as ev  # noqa: E402
import vision_eye_rates as vr  # noqa: E402  (the PFR arm, mixed screen timing, the bench with the age lane)

OUT = HERE / "results" / "eye_dark"
DARK_BG, DARK_TARGET, DARK_WIN = 0.12, 0.80, (0.02, 0.40)
ARMS = ("plain", "weight", "clump", "replay")
SEEDS = (1, 2)
K = 10.0
MELT_EVERY, MELT_GAIN, MELT_BELOW, MELT_SHARE = 100, 1.0, 92.0, 0.10
LR = 3e-4
_World = ve.World


class DarkWorld(_World):
    """Y8's world with the same layouts, targets and teacher, drawn in dark mode."""

    def render(self):
        S, TS = ve.S, ve.TS
        f = np.full((S, S), DARK_BG, dtype=np.float32)
        for x0, y0, w, h, sh in self.wins:
            f[y0:y0 + h, x0:x0 + w] = DARK_WIN[0] + (sh - 0.2) / 0.6 * (DARK_WIN[1] - DARK_WIN[0])
        if self.target is not None:
            ax, ay = int(self.target[0]), int(self.target[1])
            f[ay:ay + TS, ax:ax + TS] = DARK_TARGET
        cx, cy = int(round(self.pos[0])), int(round(self.pos[1]))
        f[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = ve.CURSOR
        return f


class DarkPractice(vr.PracticeR):
    """V9r's practice with a share of the streams drawn in dark mode (fixed per stream)."""

    def __init__(self, B, seed, dark_share):
        super().__init__(B, seed, "PFR")
        assert dark_share in (0.0, 0.5, 1.0), dark_share
        self.dark = (np.arange(B) % 2 == 0) if dark_share == 0.5 else np.full(B, dark_share == 1.0)
        for b, w in enumerate(self.worlds):
            if self.dark[b]:
                w.__class__ = DarkWorld
                self.retina.reset(b, w.render())


# ------------------------------------------------------------------------------------ density maps
def importance(net, dev, seed, windows=16, B=32, T=256):
    """Each weight's importance to skill A: the mean squared gradient of skill A's loss over V9r's practice (network
    driving 80%), scaled so that the mean over all weights is 1."""
    pr = vr.PracticeR(B, 900 + seed)
    h = torch.zeros(1, B, ve.H, device=dev)
    F = {n: torch.zeros_like(p) for n, p in net.named_parameters()}
    for k in range(windows):
        X, mv, vel, gz, reset = pr.window(T, 1.0 if k == 0 else 0.05, net, h, 0.8)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        loss, _, _, _, _, hn = ve.loss_of(net, X, mv, vel, gz, h)
        net.zero_grad(set_to_none=True)
        loss.backward()
        for n, p in net.named_parameters():
            F[n] += p.grad.detach() ** 2
        h = hn.detach()
    net.zero_grad(set_to_none=True)
    total = sum(float(t.sum()) for t in F.values())
    count = sum(t.numel() for t in F.values())
    return {n: t * (count / max(total, 1e-30)) for n, t in F.items()}


GRU_ROWS = ("gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0")


def unit_means(D, H):
    """The mean importance of each hidden unit (its rows j, H + j, 2H + j in the GRU's four tensors) and of each output
    row (head weight and bias)."""
    s = torch.zeros(H, device=D["gru.weight_ih_l0"].device)
    c = 0
    for name in GRU_ROWS:
        t = D[name]
        for g in range(3):
            part = t[g * H:(g + 1) * H]
            s += part.reshape(H, -1).sum(1)
        c += 3 * (t[0:H].reshape(H, -1).shape[1])
    unit = s / c
    hw, hb = D["head.weight"], D["head.bias"]
    head = (hw.sum(1) + hb) / (hw.shape[1] + 1)
    return unit, head


def clumped(unit, head, D, H):
    """Per-weight density tensors in which every weight of a unit (or output row) carries that unit's density."""
    out = {}
    for name in GRU_ROWS:
        t = D[name]
        shape = t.shape
        rep = unit.repeat(3)
        out[name] = rep.reshape(-1, *([1] * (len(shape) - 1))).expand(shape).clone()
    out["head.weight"] = head[:, None].expand(D["head.weight"].shape).clone()
    out["head.bias"] = head.clone()
    return out


def scales(dens):
    return {n: 1.0 / (1.0 + K * t) for n, t in dens.items()}


def scaled_step(net, opt, sc):
    """Adam's step, then every weight's change scaled by its own factor (1 everywhere = Adam's step)."""
    params = list(net.named_parameters())
    before = [p.detach().clone() for _, p in params] if sc is not None else None
    opt.step()
    if sc is not None:
        with torch.no_grad():
            for (n, p), b0 in zip(params, before):
                p.copy_(b0 + sc[n] * (p - b0))


def melt(unit, ema, share=MELT_SHARE):
    """Halve the density of the units with the largest recent dark-mode gradients; returns how many melted."""
    k = max(1, int(round(share * unit.numel())))
    idx = torch.topk(ema, k).indices
    unit[idx] *= 0.5
    return k


# ------------------------------------------------------------------------------------ training
def ckpt(arm, seed):
    return ve.WORK / f"eye_dark_{arm}_s{seed}.pt"


def train(arm, seed, dev, updates=800, B=32, T=512, reset_p=0.05, p_net=0.8):
    torch.manual_seed(seed)
    net = ev.load_net("PFR", seed, dev)
    net.train()
    H = ve.H
    sc = unit = head = ema = None
    melts = []
    t0 = time.perf_counter()
    if arm in ("weight", "clump"):
        D = importance(net, dev, seed)
        if arm == "clump":
            unit, head = unit_means(D, H)
            D = clumped(unit, head, D, H)
            ema = torch.zeros(H, device=dev)
        sc = scales(D)
        print(f"importance of skill A computed in {time.perf_counter() - t0:.0f} s; density: mean 1, median "
              f"{float(torch.cat([t.flatten() for t in D.values()]).median()):.3f}", flush=True)
    pr = DarkPractice(B, 1100 + seed, 0.5 if arm == "replay" else 1.0)
    dark = torch.from_numpy(pr.dark).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    h = torch.zeros(1, B, H, device=dev)
    print(f"V11 {arm} s{seed}: from PFR s{seed}; {updates} updates of {B} streams x {T} ticks, {int(pr.dark.sum())} "
          f"streams in dark mode; network driving {p_net:.0%}; K {K if sc is not None else 0}", flush=True)
    log, recent, acc_hist = [], [], []
    for u in range(updates):
        X, mv, vel, gz, reset = pr.window(T, reset_p if u else 1.0, net, h, p_net)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = LR * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, _, lm, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if ema is not None:
            with torch.no_grad():
                g2 = torch.zeros(H, device=dev)
                for name in GRU_ROWS:
                    gr = dict(net.named_parameters())[name].grad
                    for k in range(3):
                        g2 += (gr[k * H:(k + 1) * H] ** 2).reshape(H, -1).sum(1)
                ema.mul_(0.9).add_(0.1 * g2)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaled_step(net, opt, sc)
        h = hn.detach()
        with torch.no_grad():
            right = ((lm > 0).float() == mv).float()
            acc_d = float(right[dark].mean())
            acc_g = float(right[~dark].mean()) if (~dark).any() else float("nan")
            recent.append([float(l_move), float(l_vel), acc_d, acc_g])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.nanmean(np.array(recent, dtype=np.float64), 0) if recent else np.zeros(4)
            recent = []
            acc_hist.append(100 * float(a[2]))
            entry = dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                         move_right_dark_pct=round(100 * float(a[2]), 2),
                         move_right_grey_pct=None if math.isnan(a[3]) else round(100 * float(a[3]), 2))
            if arm == "clump" and (u + 1) % MELT_EVERY == 0 and len(acc_hist) >= 2:
                gain = acc_hist[-1] - acc_hist[-2]
                if gain < MELT_GAIN and acc_hist[-1] < MELT_BELOW:
                    n = melt(unit, ema)
                    sc = scales(clumped(unit, head, {k: v for k, v in sc.items()}, H))
                    melts.append(dict(update=u + 1, gain=round(gain, 2), units=n))
                    entry["melted_units"] = n
            log.append(entry)
            print(f"{time.strftime('%H:%M:%S')} V11 {arm} s{seed} update {u + 1:4d}/{updates}  move {a[0]:.4f}  right: "
                  f"dark {100 * a[2]:.2f}%" + ("" if math.isnan(a[3]) else f", grey {100 * a[3]:.2f}%") +
                  f"  velocity {a[1]:.4f}" + (f"  melted {entry['melted_units']} units" if "melted_units" in entry else "")
                  + f"  {(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
            if not math.isfinite(float(a[0])):
                print("loss not finite: stopping", flush=True)
                break
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), arm="PFR", v11_arm=arm, seed=seed, log=log), ckpt(arm, seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"{arm}_s{seed}.json").write_text(json.dumps(dict(
        arm=arm, init="PFR", seed=seed, updates=updates, streams=B, ticks=T, lr=LR, p_net=p_net, K=K if arm in
        ("weight", "clump") else 0, dark_streams=int(pr.dark.sum()), melts=melts, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)


# ------------------------------------------------------------------------------------ tests
def load(arm, seed, dev):
    if arm == "base":
        return ev.load_net("PFR", seed, dev)
    net = ve.EyeNet("PFR", seed).to(dev)
    net.load_state_dict(torch.load(ckpt(arm, seed), map_location=dev, weights_only=False)["model"])
    return net.eval()


def bench(net, dev, screen, streams, seed, T=ev.T_BENCH):
    ve.World = DarkWorld if screen == "dark" else _World
    try:
        return vr.bench_r(ev.logit_policy(net, dev, len(streams)), "PFR", streams, "R0", "E50", T=T,
                          drop_seed=1000 * seed + ev.TEST_SEEDS[0])
    finally:
        ve.World = _World


def test(arm, seed, dev):
    net = load(arm, seed, dev)
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for screen in ("grey", "dark"):
        t0 = time.perf_counter()
        res = bench(net, dev, screen, streams, seed)
        res.update(arm=arm, seed=seed, screen=screen, cond="E50", rule="R0", bench_seeds=list(ev.TEST_SEEDS),
                   streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
        (OUT / "test" / f"{arm}_s{seed}_{screen}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [V11 {arm} s{seed} {screen}] V2 {res['V2_hit_within_2s_pct']}  stop "
              f"{res['stop_err_median_px']}  V3 {res['V3_quiet_pct']}  ({res['run_seconds']} s)", flush=True)


def digest():
    def get(arm, seed, screen, key="V2_hit_within_2s_pct"):
        f = OUT / "test" / f"{arm}_s{seed}_{screen}.json"
        return json.loads(f.read_text()).get(key) if f.exists() else None

    L = ["V11, LEARNING DARK MODE WITHOUT FORGETTING (vision_eye_dark.py; pass_marks_v11_dark_mode.txt).",
         "From V9r's PFR networks, 800 updates. grey = skill A's screens (dark targets on mid-grey); dark = dark mode "
         "(bright targets on near-black). V9r's bench, bench seeds 9-11, 600 streams, on time, R0.",
         "arm     seed | grey V2%  stop px  V3%   | dark V2%  stop px  V3%"]
    for arm in ("base",) + ARMS:
        for s in SEEDS:
            L.append(f"{arm:7s} {s}    | {get(arm, s, 'grey')!s:>7}  {get(arm, s, 'grey', 'stop_err_median_px')!s:>7}  "
                     f"{get(arm, s, 'grey', 'V3_quiet_pct')!s:>6} | {get(arm, s, 'dark')!s:>7}  "
                     f"{get(arm, s, 'dark', 'stop_err_median_px')!s:>7}  {get(arm, s, 'dark', 'V3_quiet_pct')!s:>6}")

    def mark(fn):
        out = []
        for s in SEEDS:
            try:
                out.append(bool(fn(s)))
            except TypeError:
                out.append(False)
        return out
    m = {
        "D1 (dark mode learned): plain dark V2 >= 85%": (mark(lambda s: get("plain", s, "dark") >= 85.0), 75),
        "D2 (forgetting is real): plain grey V2 <= base grey V2 - 10": (
            mark(lambda s: get("plain", s, "grey") <= get("base", s, "grey") - 10.0), 60),
        "D3 (replay keeps both): replay grey V2 >= 90% and dark V2 >= 85%": (
            mark(lambda s: get("replay", s, "grey") >= 90.0 and get("replay", s, "dark") >= 85.0), 70),
        "D4 (density helps): weight grey V2 >= plain grey + 10 and weight dark V2 >= plain dark - 5": (
            mark(lambda s: get("weight", s, "grey") >= get("plain", s, "grey") + 10.0 and
                 get("weight", s, "dark") >= get("plain", s, "dark") - 5.0), 45),
        "D5 (clumping adds): clump grey V2 >= weight grey + 3 and clump dark V2 >= weight dark - 3": (
            mark(lambda s: get("clump", s, "grey") >= get("weight", s, "grey") + 3.0 and
                 get("clump", s, "dark") >= get("weight", s, "dark") - 3.0), 25)}
    for name, (vals, pred) in m.items():
        L.append(f"{name}: {'PASS' if vals and all(vals) else 'FAIL'} {vals} (prediction {pred}%)")
    for arm in ARMS:
        for s in SEEDS:
            f = OUT / "train" / f"{arm}_s{s}.json"
            if f.exists():
                tr = json.loads(f.read_text())
                lg = tr["log"]
                L.append(f"{arm} s{s}: {tr['seconds']:.0f} s; move right in dark mode {lg[0]['move_right_dark_pct']}% at "
                         f"update 100 -> {lg[-1]['move_right_dark_pct']}% at {lg[-1]['update']}"
                         + (f"; on grey {lg[-1]['move_right_grey_pct']}%" if lg[-1].get('move_right_grey_pct') else "")
                         + (f"; melts {[x['update'] for x in tr['melts']]}" if tr.get("melts") else ""))
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)


# ------------------------------------------------------------------------------------ selftest
def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    # 1. dark mode: same layouts, recoloured; a new target fires ON pulses
    w1, w2 = _World(np.random.default_rng([5, 99, 3]), "PFR"), DarkWorld(np.random.default_rng([5, 99, 3]), "PFR")
    same = (np.allclose(w1.pos, w2.pos) and [x[:4] for x in w1.wins] == [x[:4] for x in w2.wins] and
            ((w1.target is None and w2.target is None) or np.allclose(w1.target, w2.target)))
    f = w2.render()
    cx, cy = int(round(w2.pos[0])), int(round(w2.pos[1]))
    colours = abs(float(f[cy, cx]) - ve.CURSOR) < 1e-6 and float(f.min()) >= DARK_WIN[0] - 1e-6 and float(
        np.median(f)) <= 0.45
    w2.target = None
    r = ve.PRetina(1)
    r.reset(0, w2.render())
    w2._new_target()
    on, off = r(w2.render()[None])
    ax, ay = int(w2.target[0]), int(w2.target[1])
    blk = on[0][ay // ve.D:(ay + ve.TS - 1) // ve.D + 1, ax // ve.D:(ax + ve.TS - 1) // ve.D + 1]
    say("1. dark mode keeps the layouts, recolours them, and a new target fires ON pulses", same and colours and
        blk.sum() > 0 and off[0].sum() == 0, f"(same layout {same}; colours {colours}; ON pulses in the target's blocks "
        f"{int(blk.sum())}, OFF pulses {int(off[0].sum())})")
    # 2. importance and clumps
    net = ev.load_net("PFR", 1, dev)
    net.train()
    D = importance(net, dev, 1, windows=2, T=64)
    allv = torch.cat([t.flatten() for t in D.values()])
    unit, head = unit_means(D, ve.H)
    C = clumped(unit, head, D, ve.H)
    H = ve.H
    j = 7
    rows = [C[n][g * H + j].flatten() for n in GRU_ROWS for g in range(3)]
    const = all(torch.allclose(x, torch.full_like(x, float(unit[j]))) for x in rows)
    say("2. importance is finite with mean 1; a unit's weights all share its mean importance",
        bool(torch.isfinite(allv).all()) and abs(float(allv.mean()) - 1.0) < 1e-3 and const,
        f"(mean {float(allv.mean()):.4f}, max {float(allv.max()):.1f}; unit {j}: {float(unit[j]):.3f}, constant {const})")
    # 3. the scaled step
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 3)
    lin2 = torch.nn.Linear(4, 3)
    lin2.load_state_dict(lin.state_dict())
    o1, o2 = torch.optim.Adam(lin.parameters(), lr=0.01), torch.optim.Adam(lin2.parameters(), lr=0.01)
    x = torch.randn(5, 4)
    for o, m in ((o1, lin), (o2, lin2)):
        o.zero_grad()
        m(x).pow(2).sum().backward()
    w0 = lin2.weight.detach().clone()
    o1.step()
    sc = {"weight": torch.full((3, 4), 0.25), "bias": torch.ones(3)}
    scaled_step(lin2, o2, sc)
    good3 = torch.allclose(lin2.weight - w0, 0.25 * (lin.weight - w0), atol=1e-7) and torch.allclose(lin2.bias, lin.bias)
    say("3. the scaled step is Adam's step times each weight's factor", good3)
    # 4. practice: plain all dark, replay half; no pulses from a still screen after the reset
    p1, p2 = DarkPractice(8, 1201, 1.0), DarkPractice(8, 1202, 0.5)
    kinds = (all(isinstance(w, DarkWorld) for w in p1.worlds), sum(isinstance(w, DarkWorld) for w in p2.worlds))
    on, off = p1.retina(np.stack([w.render() for w in p1.worlds]))
    say("4. practice: every stream dark for plain, half for replay; the retina starts from the dark screens",
        kinds[0] and kinds[1] == 4 and on.sum() == 0 and off.sum() == 0, f"(plain all dark {kinds[0]}; replay dark "
        f"{kinds[1]} of 8; pulses on a still screen {int(on.sum() + off.sum())})")
    # 5. melting
    u5 = torch.ones(20)
    e5 = torch.arange(20, dtype=torch.float32)
    n5 = melt(u5, e5)
    say("5. melting halves the density of the units with the largest recent gradients", n5 == 2 and float(u5[19]) ==
        0.5 and float(u5[18]) == 0.5 and float(u5[:18].min()) == 1.0, f"({n5} units melted)")
    # 6. one update in each arm, and the bench on both screens
    losses = {}
    for arm in ARMS:
        torch.manual_seed(1)
        net = ev.load_net("PFR", 1, dev)
        net.train()
        sc = None
        if arm in ("weight", "clump"):
            Dd = importance(net, dev, 1, windows=1, T=32)
            if arm == "clump":
                uu, hh = unit_means(Dd, ve.H)
                Dd = clumped(uu, hh, Dd, ve.H)
            sc = scales(Dd)
        pr = DarkPractice(8, 1300, 0.5 if arm == "replay" else 1.0)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        h = torch.zeros(1, 8, ve.H, device=dev)
        X, mv, vel, gz, reset = pr.window(64, 1.0, net, h, 0.5)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        loss, _, _, _, _, _ = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        scaled_step(net, opt, sc)
        losses[arm] = round(float(loss.detach()), 3)
    net = ev.load_net("PFR", 1, dev)
    b_g = bench(net, dev, "grey", [(9, b) for b in range(8)], 1, T=200)
    b_d = bench(net, dev, "dark", [(9, b) for b in range(8)], 1, T=200)
    say("6. one update in each arm with a finite loss; the bench runs on both screens",
        all(math.isfinite(v) for v in losses.values()), f"(losses {losses}; 8 x 200 ticks: grey V2 "
        f"{b_g['V2_hit_within_2s_pct']}, dark V2 {b_d['V2_hit_within_2s_pct']})")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "test", "digest"))
    ap.add_argument("--arm", default="plain", choices=("base",) + ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--threads", type=int, default=0)
    o = ap.parse_args()
    if o.threads:
        torch.set_num_threads(o.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        digest()
        return 0
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} V11 {o.arm} seed {o.seed} on {dev}", flush=True)
    if o.cmd == "train":
        train(o.arm, o.seed, dev, o.updates)
    else:
        test(o.arm, o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
