"""V9d: V9r's eye practised with a wake-up blink (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9d_wake_blink.txt (9:50 am).

PFRd = V9r's networks (eye_PFR_s1..3.pt), the same lanes, fine-tuned with V9r's recipe (1,000 updates, the network
driving 80% of streams, learning rate 3e-4 on Y8's cosine schedule, mixed screen timing). Every blink compares each
periphery block with the mean of the 5 x 5 blocks around it (centre-surround) and leaves out the blocks the pointer is
on. In the practice: the periphery starts as normal at power-on and a wake-up blink comes 20-40 ticks later; 60% of
power-ons have a target, which the teacher reaches for only 10-15 ticks after the wake-up blink; power-ons at 15% of
streams a window; random blinks in half the streams (chosen every window), each tick with a chance of 1 in 100.
Tests: V9's fresh streams through V9r's bench (vision_eye_long.py's copy, which keeps each target's tick): W (wake-up
blink at tick 25) and W2 (and then every 100 ticks) at E50, no blink at E50, W at LAT1.

usage (from lane_bench/):
  python -I -B -u vision_eye_wakeblink.py check
  python -I -B -u vision_eye_wakeblink.py train --seed 1 [--updates 1000]
  python -I -B -u vision_eye_wakeblink.py test --seed 1
  python -I -B -u vision_eye_wakeblink.py digest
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
import vision_eye_rates as vr  # noqa: E402  (adds the PFR arm to vision_eye; V9r's practice and bench)
import vision_eye_blink as vb  # noqa: E402  (target masks)
import vision_eye_long as vl  # noqa: E402  (V9r's bench returning each target's tick)

OUT = HERE / "results" / "eye_wakeblink"
POWER_P = 0.15
TARGET_P = 0.6                                  # power-ons with a target in the practice (the world's own rate is 0.3)
EXTRA = (TARGET_P - ve.vs.TARGET_AT_POWER_ON) / (1.0 - ve.vs.TARGET_AT_POWER_ON)
WAKE = (20, 41)                                 # the wake-up blink, ticks after power-on (practice)
WAKE_TEST = 25
BLINK_SHARE, BLINK_RATE = 0.5, 0.01
K = 5                                           # centre-surround over K x K blocks
TESTS = (("W", "E50"), ("W2", "E50"), ("N", "E50"), ("W", "LAT1"))
_PRetina = ve.PRetina
_n_inputs, _inputs = ve.n_inputs, ve.inputs


def n_inputs(arm):
    return _n_inputs("PFR" if arm == "PFRd" else arm)


def inputs(arm, frames, on, off, worlds):
    return _inputs("PFR" if arm == "PFRd" else arm, frames, on, off, worlds)


ve.n_inputs, ve.inputs = n_inputs, inputs
ve.ARMS = tuple(ve.ARMS) + ("PFRd",)


# ------------------------------------------------------------------------------------ the blink
def box_mean(a, k=K):
    """Mean over k x k neighbourhoods of each block (edges padded by repeating), a: (B, P, P)."""
    r = k // 2
    p = np.pad(a, ((0, 0), (r, r), (r, r)), mode="edge")
    out = np.zeros_like(a)
    for dy in range(k):
        for dx in range(k):
            out += p[:, dy:dy + a.shape[1], dx:dx + a.shape[2]]
    return out / (k * k)


def pointer_blocks(frames):
    """(B, P, P): the blocks the pointer is on (its pixels are the only ones brighter than 0.9)."""
    return ve.PRetina.blocks((frames > 0.9).astype(np.float32)) > 0


def blink(retina, frames, which):
    """Blink the streams in `which`: each block's reference becomes the mean of the K x K blocks around it, except the
    pointer's blocks, which keep the brightness they have now (so they do not fire)."""
    idx = np.nonzero(which)[0]
    if len(idx) == 0:
        return
    blk = ve.PRetina.blocks(frames[idx])
    ref = np.log(box_mean(blk) + ve.EPS)
    now = np.log(blk + ve.EPS)
    pb = pointer_blocks(frames[idx])
    ref[pb] = now[pb]
    retina.ref[idx] = ref


def wake_retina(wake_at=WAKE_TEST, every=0):
    """The periphery as normal, blinking at tick wake_at and then (every > 0) every `every` ticks."""

    class WakeRetina(_PRetina):
        made = []

        def __init__(self, B):
            super().__init__(B)
            self.t = 0
            self.blinks = []
            WakeRetina.made.append(self)

        def __call__(self, frames):
            t = self.t
            if wake_at is not None and (t == wake_at or (every and t > wake_at and (t - wake_at) % every == 0)):
                blink(self, frames, np.ones(len(frames), dtype=bool))
                self.blinks.append(t)
            self.t += 1
            return super().__call__(frames)

    return WakeRetina


# ------------------------------------------------------------------------------------ practice
class PracticeD(vr.PracticeR):
    """V9r's practice with a wake-up blink after every power-on (and more targets there, which the teacher reaches for
    only after it), and random blinks in half the streams."""

    def __init__(self, B, seed, arm="PFRd"):
        super().__init__(B, seed, arm)
        self.brng = np.random.default_rng([seed, 47])
        self.wake = np.full(B, -1)
        self.last_blinkers = np.zeros(B, dtype=bool)
        self.last_counts = np.zeros(B, dtype=np.int64)
        self.powerons = self.poweron_targets = self.blinks = 0
        self.blink_share = BLINK_SHARE
        self.reset_targets = {}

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
            if w.target is None and self.brng.random() < EXTRA:
                w._new_target()
            wk = int(self.brng.integers(*WAKE))
            self.wake[b] = wk
            if w.target is not None:
                w.react = wk + int(self.brng.integers(10, 16))   # the teacher waits for the wake-up blink
            self.retina.reset(b, w.render())                     # the periphery starts as normal
            self.mix.reset(b)
            self.powerons += 1
            self.poweron_targets += int(w.target is not None)
            self.reset_targets[int(b)] = (None if w.target is None else
                                          (w.target.copy(), [list(x) for x in w.wins], w.pos.copy()))
        self.mix.draw(np.arange(B))
        blinkers = self.brng.random(B) < self.blink_share
        counts = np.zeros(B, dtype=np.int64)
        X = np.zeros((B, T, ve.n_inputs(self.arm)), dtype=np.float32)
        mv = np.zeros((B, T), dtype=np.float32)
        vel = np.zeros((B, T, 2), dtype=np.float32)
        gz = np.zeros((B, T, 2), dtype=np.float32)
        nm = nv = None
        for t in range(T):
            frames, age = self.mix(np.stack([w.render() for w in self.worlds]))
            for b, w in enumerate(self.worlds):
                w.frame_age = int(age[b])
            rnd = blinkers & (self.brng.random(B) < BLINK_RATE)
            counts += rnd
            blink(self.retina, frames, rnd | (self.wake == t))
            on, off = self.retina(frames)
            X[:, t] = ve.inputs(self.arm, frames, on, off, self.worlds)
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
        self.last_blinkers, self.last_counts = blinkers, counts
        self.blinks += int(counts.sum())
        return X, mv, vel, gz, reset


# ------------------------------------------------------------------------------------ networks
def pfrd_from_pfr(seed, dev):
    saved = torch.load(ve.ckpt_path("PFR", seed), map_location=dev, weights_only=False)
    net = ve.EyeNet("PFRd", seed).to(dev)
    net.load_state_dict(saved["model"])
    return net


def train(seed, dev, updates=1000, B=32, T=512, lr0=3e-4, p_net=0.8):
    torch.manual_seed(seed)
    net = pfrd_from_pfr(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = PracticeD(B, 300 + seed)
    h = torch.zeros(1, B, ve.H, device=dev)
    print(f"eye PFRd s{seed}: from PFR s{seed}, {ve.trainable(net):,} trainable, {ve.n_inputs('PFRd'):,} lanes in; "
          f"{updates} updates of {B} streams x {T} ticks, the network driving {p_net:.0%}; power-ons {POWER_P:.0%} a "
          f"window with a wake-up blink {WAKE[0]}-{WAKE[1] - 1} ticks later, {TARGET_P:.0%} with a target; random blinks "
          f"in {BLINK_SHARE:.0%} of streams at {BLINK_RATE} a tick; centre-surround {K} x {K}, pointer left out",
          flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        X, mv, vel, gz, reset = pr.window(T, POWER_P if u else 1.0, net, h, p_net)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, l_gaze, lm, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            recent.append([float(l_move), float(l_vel), float(((lm > 0).float() == mv).float().mean())])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            move_right_pct=round(100 * float(a[2]), 2)))
            print(f"{time.strftime('%H:%M:%S')} PFRd s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  power-ons {pr.powerons} ({pr.poweron_targets} with "
                  f"a target)  random blinks {pr.blinks}  {(time.perf_counter() - t0) / (u + 1):.2f} s/update",
                  flush=True)
            if not math.isfinite(float(a[0])):
                print("loss not finite: stopping", flush=True)
                break
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), arm="PFRd", seed=seed, log=log), ve.ckpt_path("PFRd", seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"PFRd_s{seed}.json").write_text(json.dumps(dict(
        arm="PFRd", init="PFR", seed=seed, trainable=ve.trainable(net), lanes_in=ve.n_inputs("PFRd"), updates=updates,
        streams=B, ticks=T, lr=lr0, p_net=p_net, power_on_share=POWER_P, target_at_power_on=TARGET_P, wake=list(WAKE),
        blink_share=BLINK_SHARE, blink_rate=BLINK_RATE, surround=K, powerons=pr.powerons,
        poweron_targets=pr.poweron_targets, random_blinks=pr.blinks, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)
    return net


# ------------------------------------------------------------------------------------ the bench
def run_bench(policy, arm, streams, mode, cond="E50", drop_seed=0, T=ev.T_BENCH, retina=None):
    """V9r's bench (vision_eye_long.long_bench) with W (wake-up blink at tick 25), W2 (and every 100 ticks) or N (none).
    Adds V2s_wake: targets on screen at power-on hit within 100 ticks of the wake-up blink."""
    R = retina if retina is not None else {"W": wake_retina(WAKE_TEST), "W2": wake_retina(WAKE_TEST, 100),
                                           "N": None}[mode]
    ve.PRetina = R if R is not None else _PRetina
    try:
        trec, srec, _ = vl.long_bench(policy, arm, streams, T, cond=cond, drop_seed=drop_seed, every=0)
    finally:
        ve.PRetina = _PRetina
    res = vl.numbers(trec, srec)
    first = [c for c in trec if c["power_on"]]
    found = [c for c in first if c["hit"] is not None and c["hit"] <= WAKE_TEST + 100]
    res["V2s_wake_pct"] = round(100.0 * len(found) / len(first), 2) if first else None
    res["V2s_wake_targets"] = len(first)
    return res


def load(seed, dev):
    saved = torch.load(ve.ckpt_path("PFRd", seed), map_location=dev, weights_only=False)
    net = ve.EyeNet("PFRd", seed).to(dev)
    net.load_state_dict(saved["model"])
    return net.eval()


def test(seed, dev):
    net = load(seed, dev)
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for mode, cond in TESTS:
        t0 = time.perf_counter()
        res = run_bench(ev.logit_policy(net, dev, len(streams)), "PFRd", streams, mode, cond,
                        drop_seed=1000 * seed + ev.TEST_SEEDS[0])
        res.update(arm="PFRd", init="PFR", net_seed=seed, blink=mode, rule="R0", cond=cond,
                   bench_seeds=list(ev.TEST_SEEDS), streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
        (OUT / "test" / f"PFRd_s{seed}_{mode}_{cond}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [PFRd s{seed} {mode} {cond}] V2s(wake) {res['V2s_wake_pct']} "
              f"({res['V2s_wake_targets']})  V2 {res['V2_hit_within_2s_pct']}  stop {res['stop_err_median_px']}  V3 "
              f"{res['V3_quiet_pct']}  ({res['run_seconds']} s)", flush=True)


def digest():
    L = ["V9d, THE EYE PRACTISED WITH A WAKE-UP BLINK (vision_eye_wakeblink.py; pass_marks_v9d_wake_blink.txt).",
         "PFRd = V9r's networks fine-tuned 1,000 updates with a centre-surround wake-up blink (pointer left out) 20-40 "
         "ticks after each power-on and random blinks. V9's fresh streams (bench seeds 9-11, 600 a network), R0. W = "
         "wake-up blink at tick 25; W2 = and every 100 ticks; N = no blink. V2s(wake) = targets on screen at power-on "
         "hit within 2 s of the wake-up blink.",
         "net  blink cond | V2s(wake)% (targets) | V2%     stop px  ms     | V3%    (stretches)"]
    marks = dict(E1=[], E2=[], E3=[], E4=[])
    for s in ev.NETS:
        for mode, cond in TESTS:
            f = OUT / "test" / f"PFRd_s{s}_{mode}_{cond}.json"
            x = json.loads(f.read_text()) if f.exists() else None
            if x is None:
                L.append(f"{s}    {mode:5s} {cond:5s}| missing")
            else:
                L.append(f"{s}    {mode:5s} {cond:5s}| {x['V2s_wake_pct']!s:>8}   ({x['V2s_wake_targets']:3d})     | "
                         f"{x['V2_hit_within_2s_pct']!s:>6}  {x['stop_err_median_px']!s:>6}   {x['V2_median_ms']!s:>6} | "
                         f"{x['V3_quiet_pct']!s:>6} ({x['V3_stretches']})")
            g = lambda k: (x or {}).get(k)  # noqa: E731
            if (mode, cond) == ("W", "E50"):
                marks["E1"].append(g("V2s_wake_pct") is not None and g("V2s_wake_pct") >= 80.0)
                marks["E2"].append(g("V2_hit_within_2s_pct") is not None and g("V2_hit_within_2s_pct") >= 90.0 and
                                   g("stop_err_median_px") is not None and g("stop_err_median_px") <= 1.0)
                marks["E3"].append(g("V3_quiet_pct") is not None and g("V3_quiet_pct") >= 85.0)
            if (mode, cond) == ("W2", "E50"):
                marks["E4"].append(g("V2_hit_within_2s_pct") is not None and g("V2_hit_within_2s_pct") >= 90.0 and
                                   g("V3_quiet_pct") is not None and g("V3_quiet_pct") >= 85.0)
    for k, name, pred in (("E1", "E1 (finds what is already there): W E50 V2s(wake) >= 80%", 50),
                          ("E2", "E2 (new targets unharmed): W E50 V2 >= 90% and stop <= 1.0 px", 85),
                          ("E3", "E3 (keeps still): W E50 V3 >= 85%", 70),
                          ("E4", "E4 (blinks while busy do no harm): W2 E50 V2 >= 90% and V3 >= 85%", 65)):
        m = marks[k]
        L.append(f"{name}: {'PASS' if (len(m) == 3 and all(m)) else 'FAIL'} {m} (prediction {pred}%)")
    for s in ev.NETS:
        f = OUT / "train" / f"PFRd_s{s}.json"
        if f.exists():
            tr = json.loads(f.read_text())
            lg = tr["log"]
            L.append(f"seed {s} fine-tune: {tr['seconds']:.0f} s ({tr['seconds'] / tr['updates']:.2f} s an update); move "
                     f"loss {lg[0]['move_loss']} at update 100 -> {lg[-1]['move_loss']} at {lg[-1]['update']}; "
                     f"{tr['powerons']} power-ons, {tr['poweron_targets']} with a target; {tr['random_blinks']} random "
                     f"blinks")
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

    P2 = ve.P * ve.P
    # 1. the blink
    plain = fired = ptr_fire = 0
    sizes_cs, sizes_bg = [], []
    n = i = 0
    while n < 200:
        w = ve.World(np.random.default_rng([43, 31, i]), "PFRd")
        i += 1
        if w.target is None:
            continue
        n += 1
        f = w.render()[None]
        r = _PRetina(1)
        blink(r, f, np.ones(1, dtype=bool))
        on, off = r(f)
        r0 = _PRetina(1)
        r0.ref[:] = vb.BG_LOG
        on0, off0 = r0(f)
        sizes_cs.append(int(((on + off) > 0).sum()))
        sizes_bg.append(int(((on0 + off0) > 0).sum()))
        tm, om = vb._masks(w)
        tb = ve.PRetina.blocks(tm[None].astype(np.float32))[0] > 0
        wm = np.zeros((ve.S, ve.S), dtype=bool)
        for x0, y0, ww, hh, _ in w.wins:
            wm[y0:y0 + hh, x0:x0 + ww] = True
        wb = ve.PRetina.blocks(wm[None].astype(np.float32))[0] > 0
        pb = pointer_blocks(f)[0]
        ptr_fire += int((on[0][pb] + off[0][pb]).sum() > 0)
        if not (tb & wb).any() and not (tb & pb).any():
            plain += 1
            fired += int(off[0][tb].sum() > 0)
    say("1. the blink: targets clear of windows fire, the pointer never does, the burst is smaller",
        plain > 0 and fired == plain and ptr_fire == 0 and np.median(sizes_cs) < np.median(sizes_bg),
        f"({fired} of {plain} targets clear of windows fire off pulses; the pointer fired on {ptr_fire} of {n}; blocks "
        f"firing, median: centre-surround {np.median(sizes_cs):.0f}, plain background {np.median(sizes_bg):.0f})")
    # 2, 3 and 4. the wake-up blink and the waiting teacher in the practice (random blinks switched off here)
    pr = PracticeD(48, 401)
    pr.blink_share = 0.0
    before_bad = at_ok = at_n = early_moves = late_reach = 0
    wake_ok = True
    for rep in range(4):
        X, mv, vel, gz, reset = pr.window(160, 1.0)
        for b in np.nonzero(reset)[0]:
            wk = int(pr.wake[b])
            wake_ok = wake_ok and (WAKE[0] <= wk < WAKE[1])
            rt = pr.reset_targets.get(int(b))
            if rt is None:
                continue
            tgt, wins, pos = rt
            tm = np.zeros((ve.S, ve.S), dtype=np.float32)
            ax, ay = int(tgt[0]), int(tgt[1])
            tm[ay:ay + ve.TS, ax:ax + ve.TS] = 1.0
            tb = ve.PRetina.blocks(tm[None])[0].reshape(-1) > 0
            lanes = X[b, :, :P2][:, tb] + X[b, :, P2:2 * P2][:, tb]
            at_n += 1
            before_bad += int(lanes[:wk].sum() > 0)
            at_ok += int(lanes[wk].sum() > 0)
            early_moves += int(mv[b, :wk + 10].sum() > 0)
            late_reach += int(mv[b, wk + 10:].sum() > 0)
    say("2. the wake-up blink: no pulses on a power-on target before it, pulses at it, 20-40 ticks after power-on",
        wake_ok and before_bad == 0 and at_ok == at_n and at_n > 0,
        f"({at_n} power-on targets: {before_bad} with pulses before the blink, {at_ok} with pulses at it)")
    say("3. the teacher waits for the wake-up blink, then reaches", early_moves == 0 and late_reach == at_n,
        f"({early_moves} of {at_n} moved before 10 ticks after the blink; {late_reach} reached afterwards)")
    pr4 = PracticeD(64, 402)
    for rep in range(6):
        pr4.window(4, 1.0)
    share = pr4.poweron_targets / max(pr4.powerons, 1)
    say("4. power-ons with a target in the practice: 55-65%", 0.55 <= share <= 0.65,
        f"({pr4.poweron_targets} of {pr4.powerons}, {100 * share:.1f}%)")
    # 5. random blinks
    pr = PracticeD(64, 403)
    nb = nn_ = ticks_b = blinks_b = blinks_o = 0
    for _ in range(3):
        pr.window(512, 0.0)
        nb += int(pr.last_blinkers.sum())
        nn_ += len(pr.last_blinkers)
        ticks_b += 512 * int(pr.last_blinkers.sum())
        blinks_b += int(pr.last_counts[pr.last_blinkers].sum())
        blinks_o += int(pr.last_counts[~pr.last_blinkers].sum())
    sh, rate = nb / nn_, blinks_b / max(ticks_b, 1)
    say("5. random blinks: in about half the streams, about 1 in 100 ticks, none elsewhere",
        0.35 <= sh <= 0.65 and 0.007 <= rate <= 0.013 and blinks_o == 0,
        f"(share {sh:.3f}, rate {rate:.4f} a tick, {blinks_o} in the other streams)")
    # 6. blinks off = V9r's bench
    pfr = ev.load_net("PFR", 1, dev)
    st = [(9, b) for b in range(20)]
    a = vr.bench_r(ev.logit_policy(pfr, dev, 20), "PFR", st, "R0", "E50", T=300, drop_seed=5)
    b_ = run_bench(ev.logit_policy(pfr, dev, 20), "PFR", st, "N", T=300, drop_seed=5)
    keys = vl.KEYS
    say("6. every blink off: V9r's bench numbers exactly (PFR s1, 20 x 300)", all(a[k] == b_[k] for k in keys),
        json.dumps({k: (a[k], b_[k]) for k in keys}))
    R = wake_retina(WAKE_TEST, 100)
    run_bench(ev.logit_policy(pfr, dev, 20), "PFR", st, "W2", T=450, drop_seed=5, retina=R)
    say("6. W2 blinks at 25, 125, 225, 325, 425", R.made[-1].blinks == [25, 125, 225, 325, 425],
        f"(blinked at {R.made[-1].blinks})")
    # 7. the new network, and a few updates
    pfrd = pfrd_from_pfr(1, dev).eval()
    sa, sb = pfr.state_dict(), pfrd.state_dict()
    same = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    net = pfrd_from_pfr(1, dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    pr = PracticeD(8, 404)
    h = torch.zeros(1, 8, ve.H, device=dev)
    losses = []
    for u in range(4):
        X, mv, vel, gz, reset = pr.window(128, 1.0 if u == 0 else POWER_P, net, h, 0.8)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        loss, _, _, _, _, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        losses.append(float(loss.detach()))
    say("7. PFRd starts with V9r's exact weights; 4 updates of 8 x 128 ticks", same and
        all(math.isfinite(v) for v in losses), f"(weights identical: {same}; losses {[round(v, 3) for v in losses]})")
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} PFRd seed {o.seed} on {dev}", flush=True)
    if o.cmd == "train":
        train(o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
