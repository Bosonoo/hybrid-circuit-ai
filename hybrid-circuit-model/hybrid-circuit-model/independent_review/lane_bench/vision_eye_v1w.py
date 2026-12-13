"""V9w: V9r's timing-practised eye taught to see what does not move (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9w_still_from_pfr.txt (5:08 am).

PFSR (vision_eye_v1.py's arm: Y8's PF lanes, V9s's still picture, the frame's age) built from V9r's networks
(eye_PFR_s1..3.pt) with the still picture's input weights at zero, then fine-tuned with V9r's recipe (1,000 updates,
the network driving 80% of streams, learning rate 3e-4 on Y8's cosine schedule, mixed screen timing), power-ons at 15%
of streams a window instead of 5%. Tests: V9's conditions on V9's fresh streams, through V9r's bench.

usage (from lane_bench/):
  python -I -B -u vision_eye_v1w.py check
  python -I -B -u vision_eye_v1w.py train --seed 1 [--updates 1000]
  python -I -B -u vision_eye_v1w.py test --seed 1
  python -I -B -u vision_eye_v1w.py digest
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
import vision_eye_still as vs  # noqa: E402
import vision_eye_rates as vr  # noqa: E402
import vision_eye_v1 as v1  # noqa: E402  (the PFSR arm: PF, still picture, age)

OUT = HERE / "results" / "eye_v1w"
NPF = 3074                                   # Y8's PF lanes
NST = vs.SP * vs.SP                          # the still picture's lanes
RESET_P = 0.15


def ckpt(seed):
    return ve.WORK / f"eye_PFSRw_s{seed}.pt"


def from_pfr(seed, dev):
    saved = torch.load(ve.ckpt_path("PFR", seed), map_location=dev, weights_only=False)
    sd = dict(saved["model"])
    w = sd["gru.weight_ih_l0"]                                   # [PF | age]
    z = torch.zeros(w.shape[0], NST, dtype=w.dtype, device=w.device)
    sd["gru.weight_ih_l0"] = torch.cat([w[:, :NPF], z, w[:, NPF:]], 1)   # [PF | still | age]
    net = ve.EyeNet("PFSR", seed).to(dev)
    net.load_state_dict(sd)
    return net


def train(seed, dev, updates=1000, B=32, T=512, lr0=3e-4, reset_p=RESET_P, p_net=0.8):
    torch.manual_seed(seed)
    net = from_pfr(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = vr.PracticeR(B, 300 + seed, arm="PFSR")
    h = torch.zeros(1, B, ve.H, device=dev)
    print(f"eye PFSR(w) s{seed}: from PFR s{seed}, {ve.trainable(net):,} trainable, {ve.n_inputs('PFSR'):,} lanes in; "
          f"{updates} updates of {B} streams x {T} ticks, the network driving {p_net:.0%}, power-ons {reset_p:.0%}",
          flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        X, mv, vel, gz, reset = pr.window(T, reset_p if u else 1.0, net, h, p_net)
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
            print(f"{time.strftime('%H:%M:%S')} PFSRw s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  {(time.perf_counter() - t0) / (u + 1):.2f} s/update",
                  flush=True)
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), arm="PFSR", init="PFR", seed=seed, log=log), ckpt(seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"PFSRw_s{seed}.json").write_text(json.dumps(dict(
        arm="PFSR", init="PFR", seed=seed, trainable=ve.trainable(net), lanes_in=ve.n_inputs("PFSR"), updates=updates,
        streams=B, ticks=T, lr=lr0, p_net=p_net, reset_p=reset_p, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)
    return net


def test(seed, dev):
    saved = torch.load(ckpt(seed), map_location=dev, weights_only=False)
    net = ve.EyeNet("PFSR", seed).to(dev)
    net.load_state_dict(saved["model"])
    net.eval()
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for cond in ev.CONDS:
        t0 = time.perf_counter()
        res = vr.bench_r(ev.logit_policy(net, dev, len(streams)), "PFSR", streams, "R0", cond,
                         drop_seed=1000 * seed + ev.TEST_SEEDS[0])
        res.update(arm="PFSR", init="PFR", net_seed=seed, rule="R0", cond=cond, bench_seeds=list(ev.TEST_SEEDS),
                   streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
        (OUT / "test" / f"PFSRw_s{seed}_R0_{cond}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [PFSRw s{seed} {cond}] V2 {res['V2_hit_within_2s_pct']}  stop "
              f"{res['stop_err_median_px']}  V3 {res['V3_quiet_pct']}  V2s {res['V2s_hit_within_2s_pct']}  "
              f"({res['run_seconds']} s)", flush=True)


def digest():
    L = ["V9w, THE TIMING-PRACTISED EYE TAUGHT TO SEE WHAT DOES NOT MOVE (vision_eye_v1w.py; "
         "pass_marks_v9w_still_from_pfr.txt).",
         "V9r's networks + V9s's still picture (weights from zero), fine-tuned 1,000 updates with mixed screen timing and "
         "power-ons at 15%. Fresh streams (bench seeds 9-11, 600 a network), R0. V9r = the same networks before.",
         "cond    net | V2s%    V2%    stop px  V3%    ms     | V9r: V2s%  V2%    stop px  V3%"]
    rows = {}
    rdir = HERE / "results" / "eye_rates" / "test"
    for cond in ev.CONDS:
        for s in ev.NETS:
            f = OUT / "test" / f"PFSRw_s{s}_R0_{cond}.json"
            x = json.loads(f.read_text()) if f.exists() else None
            rows[(cond, s)] = x
            g = rdir / f"PFR_s{s}_R0_{cond}.json"
            r = json.loads(g.read_text()) if g.exists() else None
            if x is None:
                L.append(f"{cond:7s} {s}   | missing")
                continue
            L.append(f"{cond:7s} {s}   | {x['V2s_hit_within_2s_pct']!s:>6}  {x['V2_hit_within_2s_pct']:6.2f} "
                     f"{x['stop_err_median_px']!s:>6}   {x['V3_quiet_pct']:6.2f} {x['V2_median_ms']!s:>6} | "
                     + (f"{r['V2s_hit_within_2s_pct']!s:>6}  {r['V2_hit_within_2s_pct']:6.2f} "
                        f"{r['stop_err_median_px']!s:>6}   {r['V3_quiet_pct']:6.2f}" if r else "missing"))

    def get(cond, s, k):
        x = rows[(cond, s)]
        return None if x is None else x[k]
    w1 = [(get("E50", s, "V2s_hit_within_2s_pct") or 0) >= 90.0 for s in ev.NETS]
    w2 = [(get("E50", s, "V2_hit_within_2s_pct") or 0) >= 90.0 and get("E50", s, "stop_err_median_px") is not None
          and get("E50", s, "stop_err_median_px") <= 1.0 for s in ev.NETS]
    w3 = [(get("LAT1", s, "V2_hit_within_2s_pct") or 0) >= 90.0 and get("LAT1", s, "stop_err_median_px") is not None
          and get("LAT1", s, "stop_err_median_px") <= 1.0 and (get("LAT1", s, "V2s_hit_within_2s_pct") or 0) >= 90.0
          for s in ev.NETS]
    w4 = [(get("E50", s, "V3_quiet_pct") or 0) >= 90.0 for s in ev.NETS]
    for name, m, p in (("W1 (finds what is already there: E50 V2s >= 90)", w1, 45),
                       ("W2 (new targets unharmed: E50 V2 >= 90, stop <= 1.0 px)", w2, 85),
                       ("W3 (timing kept: LAT1 V2 >= 90, stop <= 1.0 px, V2s >= 90)", w3, 60),
                       ("W4 (keeps still: E50 V3 >= 90)", w4, 55)):
        L.append(f"{name}: {'PASS' if all(m) else 'FAIL'} {m} (prediction {p}%)")
    for s in ev.NETS:
        f = OUT / "train" / f"PFSRw_s{s}.json"
        if f.exists():
            tr = json.loads(f.read_text())
            lg = tr["log"]
            L.append(f"seed {s} fine-tune: {tr['seconds']:.0f} s ({tr['seconds'] / tr['updates']:.2f} s an update); move "
                     f"loss {lg[0]['move_loss']} at update 100 -> {lg[-1]['move_loss']} at {lg[-1]['update']}")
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

    # compared in float64, so that the order of a float32 sum over 7,171 lanes does not hide or fake a difference
    net64 = from_pfr(1, dev).double().eval()
    saved = torch.load(ve.ckpt_path("PFR", 1), map_location=dev, weights_only=False)
    pfr = ve.EyeNet("PFR", 1).to(dev)
    pfr.load_state_dict(saved["model"])
    pfr = pfr.double().eval()
    xt = torch.rand(2, 5, ve.n_inputs("PFSR"), device=dev, dtype=torch.float64)
    x_pfr = torch.cat([xt[..., :NPF], xt[..., -1:]], -1)
    with torch.no_grad():
        o1, o2 = pfr(x_pfr), net64(xt)
    diff = max(float((o1[0] - o2[0]).abs().max()), float((o1[1] - o2[1]).abs().max()))
    say("1. built from V9r with the still picture at zero: V9r's outputs (float64)", diff < 1e-9 and
        ve.n_inputs("PFSR") == NPF + NST + 1, f"(largest difference {diff:.2e}; {ve.n_inputs('PFSR'):,} lanes)")
    net = from_pfr(1, dev)
    pr = vr.PracticeR(32, 301, arm="PFSR")
    on_targets = 0
    for u in range(4):
        pr.window(16, RESET_P if u else 1.0)
        on_targets += sum(1 for w in pr.worlds if w.ticks <= 16 and w.target is not None and w.since_target <= 16)
    say("2. practice with power-ons at 15% shows targets on screen at power-on", on_targets > 0,
        f"({on_targets} streams with a power-on target, over 4 short windows)")
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    net.train()
    h = torch.zeros(1, 32, ve.H, device=dev)
    losses = []
    for u in range(2):
        X, mv, vel, gz, reset = pr.window(96, RESET_P, net, h, 0.8)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        loss, _, _, _, _, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        losses.append(float(loss.detach()))
    say("3. 2 updates of 32 x 96 ticks", all(math.isfinite(v) for v in losses), f"(losses {[round(v, 3) for v in losses]})")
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} PFSRw seed {o.seed} on {dev}", flush=True)
    if o.cmd == "train":
        train(o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
