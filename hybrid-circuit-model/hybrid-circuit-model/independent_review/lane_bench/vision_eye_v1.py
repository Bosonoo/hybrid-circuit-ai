"""V9v: a candidate v1 eye, V9s's still picture and V9r's screen timing together (13 December 2026).
Marks and predictions: pass_marks_v9v_v1_eye.txt, written before this script runs anywhere.

PFSR = V9s's PFS (Y8's PF plus the whole screen at half resolution as plain brightness) plus V9r's frame-age lane.
Fine-tuned from the V9s networks (eye_PFS_s1..3.pt; the new lane's weights start at zero) with V9r's recipe: 1,000
updates, the network driving 80% of streams, learning rate 3e-4 on Y8's cosine schedule, each stream drawing its own
screen timing every window. Tests: V9's conditions on V9's fresh streams, with power-on targets (V2s) reported under
each, through V9r's bench.

usage (from lane_bench/):
  python -I -B -u vision_eye_v1.py check
  python -I -B -u vision_eye_v1.py train --seed 1 [--updates 1000]
  python -I -B -u vision_eye_v1.py test --seed 1
  python -I -B -u vision_eye_v1.py digest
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
import vision_eye_still as vs  # noqa: E402  (patches PFS in)
import vision_eye_rates as vr  # noqa: E402  (patches PFR in, on top)

OUT = HERE / "results" / "eye_v1"
_n_inputs, _inputs = ve.n_inputs, ve.inputs


def n_inputs(arm):
    return _n_inputs("PFS") + 1 if arm == "PFSR" else _n_inputs(arm)


def inputs(arm, frames, on, off, worlds):
    if arm == "PFSR":
        age = np.array([[getattr(w, "frame_age", 0) / 2.0] for w in worlds], dtype=np.float32)
        return np.concatenate([_inputs("PFS", frames, on, off, worlds), age], 1).astype(np.float32)
    return _inputs(arm, frames, on, off, worlds)


ve.n_inputs, ve.inputs = n_inputs, inputs
ve.ARMS = tuple(ve.ARMS) + ("PFSR",)
ve.OUT = OUT


def from_pfs(seed, dev):
    saved = torch.load(ve.ckpt_path("PFS", seed), map_location=dev, weights_only=False)
    sd = dict(saved["model"])
    w = sd["gru.weight_ih_l0"]
    sd["gru.weight_ih_l0"] = torch.cat([w, torch.zeros(w.shape[0], 1, dtype=w.dtype, device=w.device)], 1)
    net = ve.EyeNet("PFSR", seed).to(dev)
    net.load_state_dict(sd)
    return net


def train(seed, dev, updates=1000, B=32, T=512, lr0=3e-4, reset_p=0.05, p_net=0.8):
    torch.manual_seed(seed)
    net = from_pfs(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = vr.PracticeR(B, 200 + seed, arm="PFSR")
    h = torch.zeros(1, B, ve.H, device=dev)
    print(f"eye PFSR s{seed}: from PFS s{seed}, {ve.trainable(net):,} trainable, {ve.n_inputs('PFSR'):,} lanes in; "
          f"{updates} updates of {B} streams x {T} ticks, the network driving {p_net:.0%}", flush=True)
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
            print(f"{time.strftime('%H:%M:%S')} PFSR s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  {(time.perf_counter() - t0) / (u + 1):.2f} s/update",
                  flush=True)
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), arm="PFSR", seed=seed, log=log), ve.ckpt_path("PFSR", seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"PFSR_s{seed}.json").write_text(json.dumps(dict(
        arm="PFSR", seed=seed, trainable=ve.trainable(net), lanes_in=ve.n_inputs("PFSR"), updates=updates, streams=B,
        ticks=T, lr=lr0, p_net=p_net, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)
    return net


def test(seed, dev):
    saved = torch.load(ve.ckpt_path("PFSR", seed), map_location=dev, weights_only=False)
    net = ve.EyeNet("PFSR", seed).to(dev)
    net.load_state_dict(saved["model"])
    net.eval()
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for cond in ev.CONDS:
        t0 = time.perf_counter()
        res = vr.bench_r(ev.logit_policy(net, dev, len(streams)), "PFSR", streams, "R0", cond,
                         drop_seed=1000 * seed + ev.TEST_SEEDS[0])
        res.update(arm="PFSR", net_seed=seed, rule="R0", cond=cond, bench_seeds=list(ev.TEST_SEEDS),
                   streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
        (OUT / "test" / f"PFSR_s{seed}_R0_{cond}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [PFSR s{seed} {cond}] V2 {res['V2_hit_within_2s_pct']}  stop "
              f"{res['stop_err_median_px']}  V3 {res['V3_quiet_pct']}  V2s {res['V2s_hit_within_2s_pct']}  "
              f"({res['run_seconds']} s)", flush=True)


def digest():
    L = ["V9v, A CANDIDATE v1 EYE (vision_eye_v1.py; pass_marks_v9v_v1_eye.txt). PFSR = V9s's PFS + V9r's frame age, "
         "fine-tuned 1,000 updates with mixed screen timing. Fresh streams (bench seeds 9-11, 600 a network), R0.",
         "cond    net | V2s% (still)  V2%    stop px  V3%    ms"]
    rows = {}
    for cond in ev.CONDS:
        for s in ev.NETS:
            f = OUT / "test" / f"PFSR_s{s}_R0_{cond}.json"
            x = json.loads(f.read_text()) if f.exists() else None
            rows[(cond, s)] = x
            L.append(f"{cond:7s} {s}   | missing" if x is None else
                     f"{cond:7s} {s}   | {x['V2s_hit_within_2s_pct']!s:>7}      {x['V2_hit_within_2s_pct']:6.2f} "
                     f"{x['stop_err_median_px']!s:>6}   {x['V3_quiet_pct']:6.2f} {x['V2_median_ms']}")

    def ok(cond, still=True):
        out = []
        for s in ev.NETS:
            x = rows[(cond, s)]
            out.append(x is not None and x["V2_hit_within_2s_pct"] is not None and x["V2_hit_within_2s_pct"] >= 90.0
                       and x["stop_err_median_px"] is not None and x["stop_err_median_px"] <= 1.0 and
                       (not still or (x["V2s_hit_within_2s_pct"] is not None and x["V2s_hit_within_2s_pct"] >= 90.0)))
        return out
    marks = [("E50", "VV1 (on time: V2 >= 90, stop <= 1.0 px, V2s >= 90)", ok("E50")),
             ("LAT1", "VV2 (a tick late: the same three)", ok("LAT1")),
             ("E25", "VV3 (25 frames a second: the same three)", ok("E25")),
             ("LAT2", "VV4 (two ticks late: V2 >= 90 and stop <= 1.0 px)", ok("LAT2", still=False))]
    for _, name, m in marks:
        L.append(f"{name}: {'PASS' if all(m) else 'FAIL'} {m}")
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

    ws = [ve.World(np.random.default_rng(900 + b), "PFSR") for b in range(3)]
    for b, w in enumerate(ws):
        w.frame_age = b
    fr = np.stack([w.render() for w in ws])
    r = ve.PRetina(3)
    for b in range(3):
        r.reset(b, ve.World(np.random.default_rng(1), "PF").render())
    on, off = r(fr)
    x = inputs("PFSR", fr, on, off, ws)
    xs = vs.inputs("PFS", fr, on, off, ws)
    say("1. PFSR inputs = PFS inputs, then the frame age / 2", x.shape[1] == xs.shape[1] + 1 and
        np.array_equal(x[:, :-1], xs) and np.allclose(x[:, -1], [0.0, 0.5, 1.0]), f"({x.shape[1]:,} lanes)")
    net = from_pfs(1, dev).eval()
    saved = torch.load(ve.ckpt_path("PFS", 1), map_location=dev, weights_only=False)
    pfs = ve.EyeNet("PFS", 1).to(dev)
    pfs.load_state_dict(saved["model"])
    pfs.eval()
    xt = torch.rand(2, 5, ve.n_inputs("PFSR"), device=dev)
    with torch.no_grad():
        o1, o2 = pfs(xt[..., :-1]), net(xt)
    diff = max(float((o1[0] - o2[0]).abs().max()), float((o1[1] - o2[1]).abs().max()))
    say("2. PFSR from PFS, new lane at zero: the same outputs", diff < 1e-5, f"(largest difference {diff:.2e})")
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    net.train()
    pr = vr.PracticeR(8, 201, arm="PFSR")
    h = torch.zeros(1, 8, ve.H, device=dev)
    losses = []
    for u in range(3):
        X, mv, vel, gz, reset = pr.window(96, 1.0 if u == 0 else 0.0, net, h, 0.8)
        X, mv, vel, gz = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, gz))
        loss, _, _, _, _, hn = ve.loss_of(net, X, mv, vel, gz, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        losses.append(float(loss.detach()))
    say("3. 3 updates of 8 x 96 ticks", all(math.isfinite(v) for v in losses) and X.shape[-1] == ve.n_inputs("PFSR"),
        f"(losses {[round(v, 3) for v in losses]})")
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} PFSR seed {o.seed} on {dev}", flush=True)
    if o.cmd == "train":
        train(o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
