"""V10b: first strokes again, starting from Y8's pointer that works (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v10b_strokes_from_pointer.txt (7:20 am Sydney).

vision_draw.py's canvas, network shape, loss and bench, with two changes: the network starts from Y8's PF network
(eye_PF_s1..3.pt; the pen lane's input weights at zero, a pen output row with weights zero and bias -3), and the
teacher presses within 1.5 px of the dot instead of 0.5. Practice: 1,500 updates of vision_draw.py's DAgger practice,
the network driving with chance rising to 0.8 by update 500, learning rate 5e-4 on Y8's cosine schedule.

usage (from lane_bench/):
  python -I -B -u vision_draw_b.py check
  python -I -B -u vision_draw_b.py all --seed 1 [--updates 1500]
  python -I -B -u vision_draw_b.py digest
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

import vision_draw as vd  # noqa: E402
import vision_eye as ve  # noqa: E402
import draw_diag as dd  # noqa: E402

vd.STOP = 1.5                                   # the teacher presses within 1.5 px (vision_draw's _go reads STOP)
OUT = HERE / "results" / "draw_b"


def ckpt(seed):
    return ve.WORK / f"draw_b_s{seed}.pt"


def from_pf(seed, dev):
    saved = torch.load(ve.ckpt_path("PF", seed), map_location=dev, weights_only=False)
    sd = dict(saved["model"])
    w = sd["gru.weight_ih_l0"]
    sd["gru.weight_ih_l0"] = torch.cat([w, torch.zeros(w.shape[0], 1, dtype=w.dtype, device=w.device)], 1)
    hw, hb = sd["head.weight"], sd["head.bias"]
    sd["head.weight"] = torch.cat([hw, torch.zeros(1, hw.shape[1], dtype=hw.dtype, device=hw.device)], 0)
    sd["head.bias"] = torch.cat([hb, torch.full((1,), -3.0, dtype=hb.dtype, device=hb.device)], 0)
    net = vd.DrawNet(seed).to(dev)
    net.load_state_dict(sd)
    return net


def train(seed, dev, updates=1500, B=32, T=512, lr0=5e-4, reset_p=0.05, ramp=500):
    torch.manual_seed(seed)
    net = from_pf(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = vd.Practice(B, 50 + seed)
    h = torch.zeros(1, B, vd.H, device=dev)
    print(f"draw(b) s{seed}: from PF s{seed}, {vd.trainable(net):,} trainable, {vd.N_IN:,} lanes in; {updates} updates "
          f"of {B} streams x {T} ticks, DAgger to 0.8 by update {ramp}, lr {lr0}, press within {vd.STOP} px", flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / ramp)
        X, mv, vel, pn, reset = pr.window(T, reset_p if u else 1.0, net, h, p_net)
        X, mv, vel, pn = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, pn))
        h = h * torch.from_numpy(~reset).to(dev).float()[None, :, None]
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        loss, l_move, l_vel, l_pen, lm, lp, hn = vd.loss_of(net, X, mv, vel, pn, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        h = hn.detach()
        with torch.no_grad():
            recent.append([float(l_move), float(l_vel), float(l_pen), float(((lm > 0).float() == mv).float().mean()),
                           float(((lp > 0).float() == pn).float().mean())])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            pen_loss=round(float(a[2]), 4), move_right_pct=round(100 * float(a[3]), 2),
                            pen_right_pct=round(100 * float(a[4]), 2)))
            print(f"{time.strftime('%H:%M:%S')} draw(b) s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[3]:.2f}% right)  velocity {a[1]:.4f}  pen {a[2]:.4f} ({100 * a[4]:.2f}% right)  "
                  f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), seed=seed, init="PF", log=log), ckpt(seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"draw_b_s{seed}.json").write_text(json.dumps(dict(
        seed=seed, init="PF", trainable=vd.trainable(net), lanes_in=vd.N_IN, updates=updates, streams=B, ticks=T,
        lr=lr0, ramp=ramp, press_px=vd.STOP, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)
    return net


def test(seed, dev, net=None, B=200, T=1500):
    if net is None:
        saved = torch.load(ckpt(seed), map_location=dev, weights_only=False)
        net = vd.DrawNet(seed).to(dev)
        net.load_state_dict(saved["model"])
    net.eval()
    t0 = time.perf_counter()
    res = vd.run_bench(vd.net_policy(net, dev, B), B, T)
    res.update(seed=seed, trainable=vd.trainable(net), test_streams=B, test_seconds=T * 0.02,
               run_seconds=round(time.perf_counter() - t0, 1))
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / f"draw_b_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[draw(b) s{seed}] {json.dumps({k: v for k, v in res.items() if k != 'by_shape'})}", flush=True)
    vd.ckpt_path = ckpt                                   # draw_diag reads the networks through vision_draw
    d = dd.diag(seed, dev)
    (OUT / "test" / f"diag_s{seed}.json").write_text(json.dumps(d, indent=1))
    return res


def digest():
    rows = []
    L = ["V10b, FIRST STROKES FROM Y8's POINTER (vision_draw_b.py; pass_marks_v10b_strokes_from_pointer.txt). V10's bench: "
         "200 test streams of 30 s, bench seed 7; teacher presses within 1.5 px.",
         "who      | strokes  coverage  accuracy px  stray   start+finish%  quiet pen%  quiet move%  ms     jerk"]
    ref = OUT / "test" / "teacher.json"
    if ref.exists():
        r = json.loads(ref.read_text())
        L.append(f"teacher  | {r['strokes']:6d}   {r['coverage_median']}   {r['accuracy_median_px']}       "
                 f"{r['stray_median']}  {r['start_and_finish_pct']}          {r['quiet_pen_pct']}      "
                 f"{r['quiet_move_pct']}      {r['ms_median']}  {r['jerk_median']}")
    d1, d2, d3 = [], [], []
    for s in (1, 2, 3):
        f = OUT / "test" / f"draw_b_s{s}.json"
        if not f.exists():
            L.append(f"seed {s}   | missing")
            d1.append(False), d2.append(False), d3.append(False)
            continue
        r = json.loads(f.read_text())
        rows.append(r)
        L.append(f"seed {s}   | {r['strokes']:6d}   {r['coverage_median']}   {r['accuracy_median_px']}       "
                 f"{r['stray_median']}  {r['start_and_finish_pct']}          {r['quiet_pen_pct']}      "
                 f"{r['quiet_move_pct']}      {r['ms_median']}  {r['jerk_median']}")
        d1.append(r["coverage_median"] is not None and r["coverage_median"] >= 0.90 and
                  r["accuracy_median_px"] is not None and r["accuracy_median_px"] <= 1.0)
        d2.append(r["stray_median"] is not None and r["stray_median"] <= 0.05 and r["quiet_pen_pct"] is not None and
                  r["quiet_pen_pct"] >= 95.0)
        d3.append(r["start_and_finish_pct"] is not None and r["start_and_finish_pct"] >= 90.0)
    L.append(f"D1 (traces: median coverage >= 90%, median accuracy <= 1.0 px): {'PASS' if all(d1) else 'FAIL'} {d1} "
             f"(prediction 40%)")
    L.append(f"D2 (clean: median stray <= 5%, pen never down in >= 95% of stretches with no guide): "
             f"{'PASS' if all(d2) else 'FAIL'} {d2} (prediction 55%)")
    L.append(f"D3 (starts within 2 px and finishes within 3 px on >= 90% of strokes): {'PASS' if all(d3) else 'FAIL'} "
             f"{d3} (prediction 45%)")
    L += ["", "By shape (coverage / accuracy px / start+finish %), seeds 1-3:"]
    for k in vd.SHAPES:
        L.append(f"  {k:9s} " + " | ".join(f"{r['by_shape'][k]['coverage']} / {r['by_shape'][k]['accuracy']} / "
                                          f"{r['by_shape'][k]['start_finish_pct']}" for r in rows))
    L += ["", "Diagnosis (draw_diag.py, 40 fresh streams of 900 ticks a network):"]
    for s in (1, 2, 3):
        f = OUT / "test" / f"diag_s{s}.json"
        if f.exists():
            d = json.loads(f.read_text())
            L.append(f"  seed {s}: started {d['started']} of {d['strokes']} strokes; approach: speed {d['approach_speed_ratio_median']}"
                     f" of the teacher's, aim cosine {d['approach_cos_median']}, pen down {d['approach_pen_share']}; trace: "
                     f"{d['trace_ticks']} ticks, aim cosine {d['trace_cos_median']}, {d['trace_dist_median']} px off the path")
    for s in (1, 2, 3):
        f = OUT / "train" / f"draw_b_s{s}.json"
        if f.exists():
            tr = json.loads(f.read_text())
            lg = {e["update"]: e for e in tr["log"]}
            a, b = lg.get(tr["updates"] - 500, {}), lg.get(tr["updates"], {})
            L.append(f"seed {s} training: {tr['seconds']:.0f} s ({tr['seconds'] / tr['updates']:.2f} s an update); move "
                     f"loss {a.get('move_loss')} -> {b.get('move_loss')}, pen {a.get('pen_loss')} -> {b.get('pen_loss')}, "
                     f"velocity {a.get('vel_loss')} -> {b.get('vel_loss')} over the last 500 updates")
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

    net64 = from_pf(1, dev).double().eval()
    saved = torch.load(ve.ckpt_path("PF", 1), map_location=dev, weights_only=False)
    pf = ve.EyeNet("PF", 1).to(dev)
    pf.load_state_dict(saved["model"])
    pf = pf.double().eval()
    x = torch.rand(2, 5, vd.N_IN, device=dev, dtype=torch.float64)
    with torch.no_grad():
        m1, v1, _, _ = pf(x[..., :-1])
        m2, v2, p2, _ = net64(x)
    diff = max(float((m1 - m2).abs().max()), float((v1 - v2).abs().max()))
    say("1. from PF, pen lane at zero: PF's move and velocity (float64), pen starting at -3", diff < 1e-9 and
        float((p2 + 3.0).abs().max()) < 1e-9, f"(largest difference {diff:.2e})")
    res = vd.run_bench(vd.oracle, B=60, T=1500)
    good = (res["coverage_median"] >= 0.98 and res["accuracy_median_px"] <= 0.5 and res["stray_median"] <= 0.01 and
            res["start_and_finish_pct"] == 100.0 and res["quiet_pen_pct"] == 100.0)
    say("2. teacher in the loop, pressing within 1.5 px", good, json.dumps({k: v for k, v in res.items() if k != "by_shape"}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / "teacher.json").write_text(json.dumps(vd.run_bench(vd.oracle, B=200, T=1500), indent=1))
    net = from_pf(1, dev)
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    pr = vd.Practice(8, 51)
    h = torch.zeros(1, 8, vd.H, device=dev)
    losses = []
    for u in range(4):
        X, mv, vel, pn, reset = pr.window(128, 1.0 if u == 0 else 0.0, net, h, 0.5 if u >= 2 else 0.0)
        X, mv, vel, pn = (torch.from_numpy(a).to(dev) for a in (X, mv, vel, pn))
        loss, _, _, _, _, _, hn = vd.loss_of(net, X, mv, vel, pn, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        h = hn.detach()
        losses.append(float(loss.detach()))
    say("3. 4 updates of 8 x 128 ticks", all(math.isfinite(v) for v in losses), f"(losses {[round(v, 3) for v in losses]})")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "test", "all", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} draw(b) seed {o.seed} on {dev}", flush=True)
    net = None
    if o.cmd in ("train", "all"):
        net = train(o.seed, dev, o.updates)
    if o.cmd in ("test", "all"):
        test(o.seed, dev, net=net)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
