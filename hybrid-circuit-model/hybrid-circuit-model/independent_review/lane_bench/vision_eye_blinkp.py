"""V9c: V9r's eye practised with blinks (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9c_blink_practice.txt (8:04 am).

PFRb = V9r's networks (eye_PFR_s1..3.pt), the same lanes, fine-tuned with V9r's recipe (1,000 updates, the network
driving 80% of streams, learning rate 3e-4 on Y8's cosine schedule, mixed screen timing) with blinks in the practice:
every power-on blinks (the periphery starts from the plain background), power-ons at 15% of streams a window, and in
half of the streams of each window (chosen afresh) blinks at random moments, each tick with a chance of 1 in 100.
Tests: V9's fresh streams through V9b's bench: B0 and B2 at E50, no blink at E50, B0 at LAT1.

usage (from lane_bench/):
  python -I -B -u vision_eye_blinkp.py check
  python -I -B -u vision_eye_blinkp.py train --seed 1 [--updates 1000]
  python -I -B -u vision_eye_blinkp.py test --seed 1
  python -I -B -u vision_eye_blinkp.py digest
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
import vision_eye_blink as vb  # noqa: E402  (V9b's blinking bench)

OUT = HERE / "results" / "eye_blinkp"
POWER_P = 0.15
BLINK_SHARE, BLINK_RATE = 0.5, 0.01
TESTS = (("B0", "E50"), ("B2", "E50"), (None, "E50"), ("B0", "LAT1"))
_n_inputs, _inputs = ve.n_inputs, ve.inputs


def n_inputs(arm):
    return _n_inputs("PFR" if arm == "PFRb" else arm)


def inputs(arm, frames, on, off, worlds):
    return _inputs("PFR" if arm == "PFRb" else arm, frames, on, off, worlds)


ve.n_inputs, ve.inputs = n_inputs, inputs
ve.ARMS = tuple(ve.ARMS) + ("PFRb",)


class PracticeB(vr.PracticeR):
    """V9r's practice with blinks: every power-on blinks, and blinkers (half the streams, drawn every window) blink at
    random ticks with chance BLINK_RATE."""

    def __init__(self, B, seed, arm="PFRb"):
        super().__init__(B, seed, arm)
        self.brng = np.random.default_rng([seed, 43])
        self.last_blinkers = np.zeros(B, dtype=bool)
        self.last_counts = np.zeros(B, dtype=np.int64)
        self.poweron_targets = 0
        self.blinks = 0

    def window(self, T, reset_p, net=None, h=None, p_net=0.0):
        B = len(self.worlds)
        reset = self.rng.random(B) < reset_p
        drive = (self.rng.random(B) < p_net) if net is not None else np.zeros(B, dtype=bool)
        if drive.any():
            hg = h * torch.from_numpy(~reset).to(h.device).float()[None, :, None]
        for b in np.nonzero(reset)[0]:
            self.worlds[b].power_on()
            self.retina.ref[b] = vb.BG_LOG                      # every power-on blinks
            self.mix.reset(b)
            self.poweron_targets += int(self.worlds[b].target is not None)
        self.mix.draw(np.arange(B))
        blinkers = self.brng.random(B) < BLINK_SHARE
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
            blink = blinkers & (self.brng.random(B) < BLINK_RATE)
            if blink.any():
                self.retina.ref[blink] = vb.BG_LOG
                counts += blink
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


def pfrb_from_pfr(seed, dev):
    saved = torch.load(ve.ckpt_path("PFR", seed), map_location=dev, weights_only=False)
    net = ve.EyeNet("PFRb", seed).to(dev)
    net.load_state_dict(saved["model"])
    return net


def train(seed, dev, updates=1000, B=32, T=512, lr0=3e-4, p_net=0.8):
    torch.manual_seed(seed)
    net = pfrb_from_pfr(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = PracticeB(B, 200 + seed)
    h = torch.zeros(1, B, ve.H, device=dev)
    print(f"eye PFRb s{seed}: from PFR s{seed}, {ve.trainable(net):,} trainable, {ve.n_inputs('PFRb'):,} lanes in; "
          f"{updates} updates of {B} streams x {T} ticks, the network driving {p_net:.0%}; power-ons {POWER_P:.0%} a "
          f"window, each blinking; random blinks in {BLINK_SHARE:.0%} of streams at {BLINK_RATE} a tick", flush=True)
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
            print(f"{time.strftime('%H:%M:%S')} PFRb s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  power-on targets {pr.poweron_targets}  blinks "
                  f"{pr.blinks}  {(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
            if not math.isfinite(float(a[0])):
                print("loss not finite: stopping", flush=True)
                break
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), arm="PFRb", seed=seed, log=log), ve.ckpt_path("PFRb", seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"PFRb_s{seed}.json").write_text(json.dumps(dict(
        arm="PFRb", init="PFR", seed=seed, trainable=ve.trainable(net), lanes_in=ve.n_inputs("PFRb"), updates=updates,
        streams=B, ticks=T, lr=lr0, p_net=p_net, power_on_share=POWER_P, blink_share=BLINK_SHARE, blink_rate=BLINK_RATE,
        poweron_targets=pr.poweron_targets, random_blinks=pr.blinks, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)
    return net


def test(seed, dev):
    saved = torch.load(ve.ckpt_path("PFRb", seed), map_location=dev, weights_only=False)
    net = ve.EyeNet("PFRb", seed).to(dev)
    net.load_state_dict(saved["model"])
    net.eval()
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for blink, cond in TESTS:
        t0 = time.perf_counter()
        res = vb.run(ev.logit_policy(net, dev, len(streams)), "PFRb", streams, blink, cond=cond,
                     drop_seed=1000 * seed + ev.TEST_SEEDS[0])
        res.update(arm="PFRb", init="PFR", net_seed=seed, blink=blink or "none", rule="R0", cond=cond,
                   bench_seeds=list(ev.TEST_SEEDS), streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
        (OUT / "test" / f"PFRb_s{seed}_{blink or 'none'}_{cond}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [PFRb s{seed} {blink or 'none'} {cond}] V2s {res['V2s_hit_within_2s_pct']} "
              f"({res['V2s_targets']})  V2 {res['V2_hit_within_2s_pct']}  stop {res['stop_err_median_px']}  V3 "
              f"{res['V3_quiet_pct']}  ({res['run_seconds']} s)", flush=True)


def digest():
    L = ["V9c, THE EYE PRACTISED WITH BLINKS (vision_eye_blinkp.py; pass_marks_v9c_blink_practice.txt).",
         "PFRb = V9r's networks fine-tuned 1,000 updates with blinks in the practice. V9's fresh streams (bench seeds 9-11, "
         "600 a network), move read as trained (R0). Before = V9r's networks: V9r's test (none) and V9b's (B0, B2).",
         "net  blink cond | PFRb: V2s%  V2%     stop px  V3%    | before: V2s%  V2%     V3%"]
    marks = dict(C1=[], C2=[], C3=[], C4=[])
    for s in ev.NETS:
        for blink, cond in TESTS:
            f = OUT / "test" / f"PFRb_s{s}_{blink or 'none'}_{cond}.json"
            if blink is None:
                pf = vr.OUT / "test" / f"PFR_s{s}_R0_{cond}.json"
            else:
                pf = vb.OUT / "test" / f"PFR_s{s}_{blink}.json" if cond == "E50" else None
            p = json.loads(pf.read_text()) if (pf is not None and pf.exists()) else None
            before = (f"{p['V2s_hit_within_2s_pct']!s:>6}  {p['V2_hit_within_2s_pct']!s:>6}  {p['V3_quiet_pct']!s:>6}"
                      if p else "  (not run)")
            if not f.exists():
                L.append(f"{s}    {blink or 'none':5s} {cond:5s}| missing")
                x = None
            else:
                x = json.loads(f.read_text())
                L.append(f"{s}    {blink or 'none':5s} {cond:5s}| {x['V2s_hit_within_2s_pct']!s:>6}  "
                         f"{x['V2_hit_within_2s_pct']!s:>6}  {x['stop_err_median_px']!s:>6}   {x['V3_quiet_pct']!s:>6} | "
                         + before)
            g = lambda k: (x or {}).get(k)  # noqa: E731
            if (blink, cond) == ("B0", "E50"):
                marks["C1"].append(g("V2s_hit_within_2s_pct") is not None and g("V2s_hit_within_2s_pct") >= 80.0)
                marks["C2"].append(g("V2_hit_within_2s_pct") is not None and g("V2_hit_within_2s_pct") >= 90.0 and
                                   g("stop_err_median_px") is not None and g("stop_err_median_px") <= 1.0)
                marks["C3"].append(g("V3_quiet_pct") is not None and g("V3_quiet_pct") >= 85.0)
            if (blink, cond) == ("B2", "E50"):
                marks["C4"].append(g("V2_hit_within_2s_pct") is not None and g("V2_hit_within_2s_pct") >= 90.0 and
                                   g("V3_quiet_pct") is not None and g("V3_quiet_pct") >= 85.0)
    for k, name, pred in (("C1", "C1 (finds what is already there): B0 E50 V2s >= 80%", 55),
                          ("C2", "C2 (new targets unharmed): B0 E50 V2 >= 90% and stop <= 1.0 px", 85),
                          ("C3", "C3 (keeps still): B0 E50 V3 >= 85%", 70),
                          ("C4", "C4 (blinks while busy do no harm): B2 E50 V2 >= 90% and V3 >= 85%", 60)):
        m = marks[k]
        L.append(f"{name}: {'PASS' if (len(m) == 3 and all(m)) else 'FAIL'} {m} (prediction {pred}%)")
    for s in ev.NETS:
        f = OUT / "train" / f"PFRb_s{s}.json"
        if f.exists():
            tr = json.loads(f.read_text())
            lg = tr["log"]
            L.append(f"seed {s} fine-tune: {tr['seconds']:.0f} s ({tr['seconds'] / tr['updates']:.2f} s an update); move "
                     f"loss {lg[0]['move_loss']} at update 100 -> {lg[-1]['move_loss']} at {lg[-1]['update']}; "
                     f"{tr['poweron_targets']} targets at power-on, {tr['random_blinks']} random blinks")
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

    P2 = ve.P * ve.P
    # 1. power-on blinks: a target on the plain background shows its off pulses on the first tick
    pr = PracticeB(64, 301)
    seen = shown = 0
    for _ in range(3):
        X, *_ = pr.window(1, 1.0)
        for b, w in enumerate(pr.worlds):
            if w.target is None:
                continue
            tm, om = vb._masks(w)
            tb = ve.PRetina.blocks(tm[None].astype(np.float32))[0] > 0
            ob = ve.PRetina.blocks(om[None].astype(np.float32))[0] > 0
            if (tb & ob).any():
                continue
            seen += 1
            off = X[b, 0, P2:2 * P2].reshape(ve.P, ve.P)
            shown += int(off[tb].sum() > 0)
    say("1. every power-on blinks: targets on the plain background fire on the first tick", seen > 0 and shown == seen,
        f"({shown} of {seen})")
    # 2. random blinks in about half the streams, about 1 in 100 ticks in those, none in the others
    pr = PracticeB(64, 302)
    nb = n = ticks_b = blinks_b = blinks_o = 0
    for _ in range(3):
        pr.window(512, 0.0)
        nb += int(pr.last_blinkers.sum())
        n += len(pr.last_blinkers)
        ticks_b += 512 * int(pr.last_blinkers.sum())
        blinks_b += int(pr.last_counts[pr.last_blinkers].sum())
        blinks_o += int(pr.last_counts[~pr.last_blinkers].sum())
    share, rate = nb / n, blinks_b / max(ticks_b, 1)
    say("2. random blinks: in about half the streams, about 1 in 100 ticks, none elsewhere",
        0.35 <= share <= 0.65 and 0.007 <= rate <= 0.013 and blinks_o == 0,
        f"(share {share:.3f}, rate {rate:.4f} a tick, {blinks_o} blinks in the other streams)")
    # 3. PFRb starts as V9r's network, and V9b's bench runs with it
    pfr = ev.load_net("PFR", 1, dev)
    pfrb = pfrb_from_pfr(1, dev).eval()
    sa, sb = pfr.state_dict(), pfrb.state_dict()
    same = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    x = torch.rand(4, 7, ve.n_inputs("PFRb"), device=dev)
    with torch.no_grad():
        o1, o2 = pfr(x), pfrb(x)
    diff = max(float((o1[0] - o2[0]).abs().max()), float((o1[1] - o2[1]).abs().max()))
    res = vb.run(ev.logit_policy(pfrb, dev, 8), "PFRb", [(9, b) for b in range(8)], "B0", T=200, drop_seed=5)
    say("3. PFRb from PFR: the same weights and outputs; V9b's bench runs with it", same and diff < 1e-5,
        f"(weights identical: {same}; largest output difference {diff:.1e}; 8 streams x 200 ticks: V2 "
        f"{res['V2_hit_within_2s_pct']}, V2s {res['V2s_hit_within_2s_pct']} of {res['V2s_targets']})")
    # 4. a few updates
    net = pfrb_from_pfr(1, dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    pr = PracticeB(8, 303)
    h = torch.zeros(1, 8, ve.H, device=dev)
    losses = []
    t0 = time.perf_counter()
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
    say("4. 4 updates of 8 x 128 ticks", all(math.isfinite(v) for v in losses),
        f"(losses {[round(v, 3) for v in losses]}, {time.perf_counter() - t0:.1f} s; {pr.blinks} random blinks, "
        f"{pr.poweron_targets} targets at power-on)")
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} PFRb seed {o.seed} on {dev}", flush=True)
    if o.cmd == "train":
        train(o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
