"""V9e: a small shared "where" front end for the eye (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9e_conv_front.txt (11:35 am).

PFRw = V9r's networks (eye_PFR_s1..3.pt) with a front end that uses the same weights everywhere on the screen: a
convolution over the periphery's on and off maps (32 x 32 blocks; 2 -> 8 -> 8 -> 1 channels, 3 x 3, 3 x 3, 1 x 1) scores
every block for "a target is here", plus one learned score for "no target here". A softmax over the 1,025 scores gives
three new GRU lanes: s (the chance a target is showing), s * x and s * y (x, y: the scores' weighted mean place, in the
hand sense's units). The GRU's weights for the new lanes start at zero. The front end also learns from the teacher:
on ticks with pulses, the answer is the block at the target's centre if the target's own blocks have pulses, else "no
target here" (cross-entropy, weight 0.1; target ticks and other ticks averaged separately, the others counting half).
Practice: V9d's (vision_eye_wakeblink.PracticeD), 1,000 updates, learning rate 3e-4 (GRU, head) and 1e-3 (front end)
on Y8's cosine schedule, the network's share of driving rising from 0 to 0.8 over the first 200 updates.
Tests: V9d's bench (W, W2 at E50; no blink at E50; W at LAT1) on V9's fresh streams.

usage (from lane_bench/):
  python -I -B -u vision_eye_where.py check
  python -I -B -u vision_eye_where.py train --seed 1 [--updates 1000]
  python -I -B -u vision_eye_where.py test --seed 1
  python -I -B -u vision_eye_where.py digest
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_eye as ve  # noqa: E402
import vision_eye_eval as ev  # noqa: E402
import vision_eye_rates as vr  # noqa: E402  (adds the PFR arm)
import vision_eye_long as vl  # noqa: E402
import vision_eye_wakeblink as vw  # noqa: E402  (V9d's practice, blink and bench)

OUT = HERE / "results" / "eye_where"
P, D, TS = ve.P, ve.D, ve.TS
P2 = P * P
N_PFR = ve.n_inputs("PFR")
LAMBDA = 0.1
RAMP = 200
LR_GRU, LR_FRONT = 3e-4, 1e-3
TESTS = vw.TESTS
_n_inputs, _inputs = ve.n_inputs, ve.inputs


def n_inputs(arm):
    return _n_inputs("PFR" if arm == "PFRw" else arm)


def inputs(arm, frames, on, off, worlds):
    return _inputs("PFR" if arm == "PFRw" else arm, frames, on, off, worlds)


ve.n_inputs, ve.inputs = n_inputs, inputs
ve.ARMS = tuple(ve.ARMS) + ("PFRw",)


class WhereEye(nn.Module):
    """V9r's GRU and head, with three more lanes from a shared convolutional "where" front end."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.arm = "PFRw"
        self.conv = nn.Sequential(nn.Conv2d(2, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(8, 1, 1))
        self.nothing = nn.Parameter(torch.zeros(()))
        self.gru = nn.GRU(N_PFR + 3, ve.H, batch_first=True)
        self.head = nn.Linear(ve.H, 3)
        g = (torch.arange(P, dtype=torch.float32) + 0.5) / P * 2.0 - 1.0     # block centres in the hand sense's units
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("gx", gx.reshape(-1), persistent=False)
        self.register_buffer("gy", gy.reshape(-1), persistent=False)
        self.last_logits = None

    def front(self):
        return list(self.conv.parameters()) + [self.nothing]

    def where(self, x):
        B, T, _ = x.shape
        m = x[..., :2 * P2].reshape(B * T, 2, P, P)
        bl = self.conv(m.to(self.nothing.dtype)).reshape(B, T, P2)
        logits = torch.cat([bl, self.nothing.expand(B, T, 1)], -1)
        self.last_logits = logits
        p = torch.softmax(logits, -1)[..., :P2]
        return torch.stack([p.sum(-1), (p * self.gx).sum(-1), (p * self.gy).sum(-1)], -1)

    def forward(self, x, h=None):
        z = torch.cat([x, self.where(x).to(x.dtype)], -1)
        o, h = self.gru(z, h)
        zz = self.head(o)
        return zz[..., 0], ve.VMAX * torch.tanh(zz[..., 1:3]), None, h


def from_pfr(seed, dev):
    saved = torch.load(ve.ckpt_path("PFR", seed), map_location=dev, weights_only=False)
    sd = dict(saved["model"])
    w = sd["gru.weight_ih_l0"]
    sd["gru.weight_ih_l0"] = torch.cat([w, torch.zeros(w.shape[0], 3, dtype=w.dtype, device=w.device)], 1)
    net = WhereEye(seed).to(dev)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("conv.") or k == "nothing" for k in missing), (missing, unexpected)
    return net


def target_label(w, tot_b):
    """The answer for one stream on one tick: the target's centre block if its blocks have pulses, else P2."""
    if w.target is None:
        return P2
    ax, ay = int(w.target[0]), int(w.target[1])
    if tot_b[ay // D:(ay + TS - 1) // D + 1, ax // D:(ax + TS - 1) // D + 1].sum() <= 0:
        return P2
    cx, cy = w.centre()
    return int(cy) // D * P + int(cx) // D


class PracticeW(vw.PracticeD):
    """V9d's practice, also giving the front end's answers (B, T): a block, P2 (no target here) or -100 (no pulses)."""

    def window(self, T, reset_p, net=None, h=None, p_net=0.0):
        B = len(self.worlds)
        reset = self.rng.random(B) < reset_p
        drive = (self.rng.random(B) < p_net) if net is not None else np.zeros(B, dtype=bool)
        if drive.any():
            hg = h * torch.from_numpy(~reset).to(h.device).float()[None, :, None]
        self.wake[:] = -1
        self.reset_targets = {}
        for b in np.nonzero(reset)[0]:
            w = self.worlds[b]
            w.power_on()
            if w.target is None and self.brng.random() < vw.EXTRA:
                w._new_target()
            wk = int(self.brng.integers(*vw.WAKE))
            self.wake[b] = wk
            if w.target is not None:
                w.react = wk + int(self.brng.integers(10, 16))
            self.retina.reset(b, w.render())
            self.mix.reset(b)
            self.powerons += 1
            self.poweron_targets += int(w.target is not None)
            self.reset_targets[int(b)] = (None if w.target is None else
                                          (w.target.copy(), [list(x) for x in w.wins], w.pos.copy()))
        self.mix.draw(np.arange(B))
        blinkers = self.brng.random(B) < self.blink_share
        counts = np.zeros(B, dtype=np.int64)
        X = np.zeros((B, T, ve.n_inputs(self.arm)), dtype=np.float32)
        Y = np.full((B, T), -100, dtype=np.int64)
        mv = np.zeros((B, T), dtype=np.float32)
        vel = np.zeros((B, T, 2), dtype=np.float32)
        gz = np.zeros((B, T, 2), dtype=np.float32)
        self.onsets = []
        nm = nv = None
        for t in range(T):
            frames, age = self.mix(np.stack([w.render() for w in self.worlds]))
            for b, w in enumerate(self.worlds):
                w.frame_age = int(age[b])
            rnd = blinkers & (self.brng.random(B) < vw.BLINK_RATE)
            counts += rnd
            vw.blink(self.retina, frames, rnd | (self.wake == t))
            on, off = self.retina(frames)
            X[:, t] = ve.inputs(self.arm, frames, on, off, self.worlds)
            tot = on + off
            for b, w in enumerate(self.worlds):
                if tot[b].sum() > 0:
                    Y[b, t] = target_label(w, tot[b])
            if drive.any():
                with torch.no_grad():
                    lm, vv, gg, hg = net(torch.from_numpy(X[:, t]).to(hg.device)[:, None], hg)
                nm, nv = (lm[:, 0] > 0).cpu().numpy(), vv[:, 0].double().cpu().numpy()
            for b, w in enumerate(self.worlds):
                m, v = w.teacher()
                mv[b, t], vel[b, t] = m, v
                if drive[b]:
                    w.step(bool(nm[b]), nv[b], None, practice=False)
                else:
                    w.step(practice=True)
                if w.event == "target":
                    cx, cy = w.centre()
                    self.onsets.append((b, t + 1, int(cy) // D * P + int(cx) // D))
        self.last_blinkers, self.last_counts = blinkers, counts
        self.blinks += int(counts.sum())
        return X, mv, vel, gz, reset, Y


def aux_loss(logits, Y):
    """The front end's loss (target ticks, plus half the other ticks with pulses) and how often its best block is within
    one block of the target's centre on target ticks."""
    lg = logits.reshape(-1, P2 + 1).float()
    y = Y.reshape(-1)
    tgt = (y >= 0) & (y < P2)
    oth = y == P2
    ce = F.cross_entropy(lg, y.clamp(min=0), reduction="none")
    zero = lg.sum() * 0.0
    aux = (ce[tgt].mean() if tgt.any() else zero) + 0.5 * (ce[oth].mean() if oth.any() else zero)
    if tgt.any():
        best = lg[tgt][:, :P2].argmax(-1)
        yy = y[tgt]
        near = (((best // P) - (yy // P)).abs() <= 1) & (((best % P) - (yy % P)).abs() <= 1)
        acc = float(near.float().mean())
    else:
        acc = float("nan")
    return aux, acc, int(tgt.sum())


def train(seed, dev, updates=1000, B=32, T=512, p_net_max=0.8):
    torch.manual_seed(seed)
    net = from_pfr(seed, dev)
    front = set(id(p) for p in net.front())
    rest = [p for p in net.parameters() if id(p) not in front]
    opt = torch.optim.Adam([dict(params=rest, lr=LR_GRU, base=LR_GRU),
                            dict(params=net.front(), lr=LR_FRONT, base=LR_FRONT)])
    pr = PracticeW(B, 500 + seed, arm="PFRw")
    h = torch.zeros(1, B, ve.H, device=dev)
    print(f"eye PFRw s{seed}: from PFR s{seed}, {sum(p.numel() for p in net.parameters()):,} trainable "
          f"({sum(p.numel() for p in net.front()):,} in the front end); {updates} updates of {B} streams x {T} ticks, "
          f"the network driving up to {p_net_max:.0%} by update {RAMP}; V9d's practice", flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(p_net_max, p_net_max * u / RAMP)
        X, mv, vel, gz, reset, Y = pr.window(T, vw.POWER_P if u else 1.0, net, h, p_net)
        X, mv, vel, gz, Y = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz, Y))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = g["base"] * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, l_gaze, lm, hn = ve.loss_of(net, X, mv, vel, gz, h)
        aux, acc, n_t = aux_loss(net.last_logits, Y)
        total = loss + LAMBDA * aux
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            recent.append([float(l_move), float(l_vel), float(((lm > 0).float() == mv).float().mean()), float(aux),
                           acc if n_t else np.nan])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.nanmean(np.array(recent, dtype=np.float64), 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            move_right_pct=round(100 * float(a[2]), 2), front_loss=round(float(a[3]), 4),
                            front_near_pct=round(100 * float(a[4]), 2)))
            print(f"{time.strftime('%H:%M:%S')} PFRw s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  front {a[3]:.3f} (best block near the target "
                  f"{100 * a[4]:.1f}%)  {(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
            if not math.isfinite(float(a[0])):
                print("loss not finite: stopping", flush=True)
                break
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), arm="PFRw", seed=seed, log=log), ve.ckpt_path("PFRw", seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"PFRw_s{seed}.json").write_text(json.dumps(dict(
        arm="PFRw", init="PFR", seed=seed, front_weights=sum(p.numel() for p in net.front()), updates=updates,
        streams=B, ticks=T, lr_gru=LR_GRU, lr_front=LR_FRONT, ramp=RAMP, aux_weight=LAMBDA, powerons=pr.powerons,
        poweron_targets=pr.poweron_targets, random_blinks=pr.blinks, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)
    return net


def load(seed, dev):
    saved = torch.load(ve.ckpt_path("PFRw", seed), map_location=dev, weights_only=False)
    net = WhereEye(seed).to(dev)
    net.load_state_dict(saved["model"])
    return net.eval()


def test(seed, dev):
    net = load(seed, dev)
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for mode, cond in TESTS:
        t0 = time.perf_counter()
        res = vw.run_bench(ev.logit_policy(net, dev, len(streams)), "PFRw", streams, mode, cond,
                           drop_seed=1000 * seed + ev.TEST_SEEDS[0])
        res.update(arm="PFRw", init="PFR", net_seed=seed, blink=mode, rule="R0", cond=cond,
                   bench_seeds=list(ev.TEST_SEEDS), streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
        (OUT / "test" / f"PFRw_s{seed}_{mode}_{cond}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [PFRw s{seed} {mode} {cond}] V2s(wake) {res['V2s_wake_pct']} "
              f"({res['V2s_wake_targets']})  V2 {res['V2_hit_within_2s_pct']}  stop {res['stop_err_median_px']}  V3 "
              f"{res['V3_quiet_pct']}  ({res['run_seconds']} s)", flush=True)


def digest():
    L = ["V9e, A SMALL SHARED 'WHERE' FRONT END FOR THE EYE (vision_eye_where.py; pass_marks_v9e_conv_front.txt).",
         "PFRw = V9r's networks with a convolutional front end (about 750 weights) giving three new lanes, fine-tuned "
         "1,000 updates with V9d's practice and the front end's own loss. V9's fresh streams (bench seeds 9-11, 600 a "
         "network), R0. W = wake-up blink at tick 25; W2 = and every 100 ticks; N = no blink. V2s(wake) = targets on "
         "screen at power-on hit within 2 s of the wake-up blink.",
         "net  blink cond | V2s(wake)% (targets) | V2%     stop px  ms     | V3%    (stretches)"]
    marks = dict(F1=[], F2=[], F3=[], F4=[])
    for s in ev.NETS:
        for mode, cond in TESTS:
            f = OUT / "test" / f"PFRw_s{s}_{mode}_{cond}.json"
            x = json.loads(f.read_text()) if f.exists() else None
            if x is None:
                L.append(f"{s}    {mode:5s} {cond:5s}| missing")
            else:
                L.append(f"{s}    {mode:5s} {cond:5s}| {x['V2s_wake_pct']!s:>8}   ({x['V2s_wake_targets']:3d})     | "
                         f"{x['V2_hit_within_2s_pct']!s:>6}  {x['stop_err_median_px']!s:>6}   {x['V2_median_ms']!s:>6} | "
                         f"{x['V3_quiet_pct']!s:>6} ({x['V3_stretches']})")
            g = lambda k: (x or {}).get(k)  # noqa: E731
            if (mode, cond) == ("W", "E50"):
                marks["F1"].append(g("V2s_wake_pct") is not None and g("V2s_wake_pct") >= 80.0)
                marks["F2"].append(g("V2_hit_within_2s_pct") is not None and g("V2_hit_within_2s_pct") >= 90.0 and
                                   g("stop_err_median_px") is not None and g("stop_err_median_px") <= 1.0)
                marks["F3"].append(g("V3_quiet_pct") is not None and g("V3_quiet_pct") >= 85.0)
            if (mode, cond) == ("W2", "E50"):
                marks["F4"].append(g("V2_hit_within_2s_pct") is not None and g("V2_hit_within_2s_pct") >= 90.0 and
                                   g("V3_quiet_pct") is not None and g("V3_quiet_pct") >= 85.0)
    for k, name, pred in (("F1", "F1 (finds what is already there): W E50 V2s(wake) >= 80%", 40),
                          ("F2", "F2 (new targets unharmed): W E50 V2 >= 90% and stop <= 1.0 px", 80),
                          ("F3", "F3 (keeps still): W E50 V3 >= 85%", 70),
                          ("F4", "F4 (blinks while busy do no harm): W2 E50 V2 >= 90% and V3 >= 85%", 55)):
        m = marks[k]
        L.append(f"{name}: {'PASS' if (len(m) == 3 and all(m)) else 'FAIL'} {m} (prediction {pred}%)")
    for s in ev.NETS:
        f = OUT / "train" / f"PFRw_s{s}.json"
        if f.exists():
            tr = json.loads(f.read_text())
            lg = tr["log"]
            L.append(f"seed {s} fine-tune: {tr['seconds']:.0f} s ({tr['seconds'] / tr['updates']:.2f} s an update); move "
                     f"loss {lg[0]['move_loss']} at update 100 -> {lg[-1]['move_loss']} at {lg[-1]['update']}; front "
                     f"end's best block near the target {lg[0]['front_near_pct']}% -> {lg[-1]['front_near_pct']}% "
                     f"(last 100 updates)")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    # 1. the new network = V9r's, whatever the front end says
    pfr = ev.load_net("PFR", 1, dev).double()
    net = from_pfr(1, dev).double().eval()
    with torch.no_grad():
        for p in net.conv.parameters():
            p.normal_()
    x = torch.rand(2, 5, N_PFR, device=dev, dtype=torch.float64) * 2
    with torch.no_grad():
        m1, v1, _, _ = pfr(x)
        m2, v2, _, _ = net(x)
    diff = max(float((m1 - m2).abs().max()), float((v1 - v2).abs().max()))
    say("1. the new network gives V9r's outputs (float64), whatever the front end says", diff < 1e-9,
        f"(largest difference {diff:.2e})")
    # 2. the front end's answers in the practice
    pr = PracticeW(32, 601, arm="PFRw")
    pr.blink_share = 0.0
    n_on = good_on = n_t = n_o = n_skip = 0
    for _ in range(3):
        X, mv, vel, gz, reset, Y = pr.window(512, 0.0)
        for b, t, cb in pr.onsets:                    # the target shows in the frame seen 0-11 ticks later (timing)
            if t + 12 > Y.shape[1]:
                continue
            n_on += 1
            good_on += int((Y[b, t:t + 12] == cb).any())
        n_t += int(((Y >= 0) & (Y < P2)).sum())
        n_o += int((Y == P2).sum())
        n_skip += int((Y == -100).sum())
    say("2. the front end's answers: new targets labelled at their centre block when they show (within 12 ticks)",
        n_on > 0 and good_on >= 0.95 * n_on,
        f"({good_on} of {n_on} new targets; {n_t} target ticks, {n_o} ticks with pulses elsewhere only, {n_skip} ticks "
        f"without pulses left out)")
    # 3. the front end can learn alone
    net = from_pfr(1, dev)
    for p in net.parameters():
        p.requires_grad_(False)
    for p in net.front():
        p.requires_grad_(True)
    opt = torch.optim.Adam(net.front(), lr=3e-3)
    pr = PracticeW(16, 602, arm="PFRw")
    t0 = time.perf_counter()
    for u in range(80):
        X, mv, vel, gz, reset, Y = pr.window(128, 0.15 if u else 1.0)
        X, Y = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
        net.where(X)
        aux, acc, n_tt = aux_loss(net.last_logits, Y)
        opt.zero_grad(set_to_none=True)
        aux.backward()
        opt.step()
    accs, ns = [], 0
    with torch.no_grad():
        for _ in range(4):
            X, mv, vel, gz, reset, Y = pr.window(128, 0.15)
            X, Y = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
            net.where(X)
            aux, acc, n_tt = aux_loss(net.last_logits, Y)
            if n_tt:
                accs.append(acc * n_tt)
                ns += n_tt
    near = sum(accs) / max(ns, 1)
    say("3. the front end learns alone: best block within one block of the target on half the target ticks",
        ns > 0 and near >= 0.5, f"({100 * near:.1f}% of {ns} target ticks after 80 updates, {time.perf_counter() - t0:.0f} s)")
    # 4. a few full updates, and V9d's bench with the new network
    net = from_pfr(1, dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    pr = PracticeW(8, 603, arm="PFRw")
    h = torch.zeros(1, 8, ve.H, device=dev)
    losses = []
    for u in range(4):
        X, mv, vel, gz, reset, Y = pr.window(128, 1.0 if u == 0 else vw.POWER_P, net, h, 0.5)
        X, mv, vel, gz, Y = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz, Y))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        loss, _, _, _, _, hn = ve.loss_of(net, X, mv, vel, gz, h)
        aux, _, _ = aux_loss(net.last_logits, Y)
        total = loss + LAMBDA * aux
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        h = hn.detach()
        losses.append(float(total.detach()))
    res = vw.run_bench(ev.logit_policy(net.eval(), dev, 8), "PFRw", [(9, b) for b in range(8)], "W", T=200, drop_seed=5)
    say("4. 4 full updates with a finite loss; V9d's bench runs with the new network",
        all(math.isfinite(v) for v in losses) and res["V2_targets"] >= 0,
        f"(losses {[round(v, 3) for v in losses]}; 8 x 200 ticks: V2 {res['V2_hit_within_2s_pct']}, V2s(wake) "
        f"{res['V2s_wake_pct']} of {res['V2s_wake_targets']})")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "test", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1000)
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} PFRw seed {o.seed} on {dev}", flush=True)
    if o.cmd == "train":
        train(o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
