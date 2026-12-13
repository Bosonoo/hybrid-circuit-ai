"""V10c: first strokes with the start shown as a pointer target (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v10c_staged_strokes.txt (9:30 am Sydney).

V10b (vision_draw_b.py) with one change, to what is shown: a new stroke starts with the start alone, drawn as a pointer
target of Y8's world (a black 4 x 4 square centred on the path's start), and the rest of the guide (the grey path)
appears only once the pen is down within 2 px of the start. Everything else as V10b: the teacher presses within 1.5 px;
the network starts from Y8's PF network (pen lane and pen output added at zero, pen bias -3); 1,500 updates of
vision_draw.py's DAgger practice, the network driving with chance rising to 0.8 by update 500, learning rate 5e-4 on
Y8's cosine schedule; V10's bench (200 streams of 30 s, bench seed 7) and draw_diag.py's diagnosis, both on the staged
display.

usage (from lane_bench/):
  python -I -B -u vision_draw_c.py check
  python -I -B -u vision_draw_c.py all --seed 1 [--updates 1500]
  python -I -B -u vision_draw_c.py digest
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
OUT = HERE / "results" / "draw_c"
_DrawWorld = vd.DrawWorld


def start_square(start):
    """Top-left pixel of the 4 x 4 square centred on the start (its centre within 0.5 px of the start)."""
    return tuple(int(round(float(v) - (ve.TS - 1) / 2.0)) for v in start)


class StagedWorld(_DrawWorld):
    """vision_draw.DrawWorld, showing the start alone as a pointer target until the pen is down on it."""

    def render(self):
        f = np.full((vd.S, vd.S), vd.BG, dtype=np.float32)
        if self.guide is not None:
            if self.phase != "approach":
                f[self.guide.mask] = vd.GUIDE
            x0, y0 = start_square(self.guide.start)
            f[max(y0, 0):y0 + ve.TS, max(x0, 0):x0 + ve.TS] = ve.TARGET
        f[self.ink] = vd.INK
        cx, cy = int(round(self.pos[0])), int(round(self.pos[1]))
        f[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = vd.CURSOR
        return f


vd.DrawWorld = StagedWorld                      # vision_draw's practice and bench, and draw_diag, build worlds from it


def ckpt(seed):
    return ve.WORK / f"draw_c_s{seed}.pt"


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
    pr = vd.Practice(B, 60 + seed)
    h = torch.zeros(1, B, vd.H, device=dev)
    print(f"draw(c) s{seed}: from PF s{seed}, {vd.trainable(net):,} trainable, {vd.N_IN:,} lanes in; {updates} updates "
          f"of {B} streams x {T} ticks, DAgger to 0.8 by update {ramp}, lr {lr0}, press within {vd.STOP} px; the start "
          f"shown alone as a target until the pen is down on it", flush=True)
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
            print(f"{time.strftime('%H:%M:%S')} draw(c) s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[3]:.2f}% right)  velocity {a[1]:.4f}  pen {a[2]:.4f} ({100 * a[4]:.2f}% right)  "
                  f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), seed=seed, init="PF", log=log), ckpt(seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"draw_c_s{seed}.json").write_text(json.dumps(dict(
        seed=seed, init="PF", trainable=vd.trainable(net), lanes_in=vd.N_IN, updates=updates, streams=B, ticks=T,
        lr=lr0, ramp=ramp, press_px=vd.STOP, staged=True, seconds=secs, log=log), indent=1))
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
    (OUT / "test" / f"draw_c_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[draw(c) s{seed}] {json.dumps({k: v for k, v in res.items() if k != 'by_shape'})}", flush=True)
    vd.ckpt_path = ckpt                                   # draw_diag reads the networks through vision_draw
    d = dd.diag(seed, dev)
    (OUT / "test" / f"diag_s{seed}.json").write_text(json.dumps(d, indent=1))
    return res


def _row(r):
    return (f"{r['strokes']:6d}   {r['started_pct']!s:>6}   {r['coverage_median']}   {r['accuracy_median_px']}       "
            f"{r['stray_median']}  {r['start_and_finish_pct']}          {r['quiet_pen_pct']}      "
            f"{r['quiet_move_pct']}      {r['ms_median']}  {r['jerk_median']}")


def digest():
    rows = []
    L = ["V10c, FIRST STROKES WITH THE START SHOWN AS A TARGET (vision_draw_c.py; pass_marks_v10c_staged_strokes.txt). "
         "V10's bench on the staged display: 200 test streams of 30 s, bench seed 7; teacher presses within 1.5 px. "
         "started% = the first press within 2 px of the start.",
         "who      | strokes  started%  coverage  accuracy px  stray   start+finish%  quiet pen%  quiet move%  ms     jerk"]
    ref = OUT / "test" / "teacher.json"
    if ref.exists():
        L.append("teacher  | " + _row(json.loads(ref.read_text())))
    d0, d1, d2, d3 = [], [], [], []
    for s in (1, 2, 3):
        f = OUT / "test" / f"draw_c_s{s}.json"
        if not f.exists():
            L.append(f"seed {s}   | missing")
            d0.append(False), d1.append(False), d2.append(False), d3.append(False)
            continue
        r = json.loads(f.read_text())
        rows.append(r)
        L.append(f"seed {s}   | " + _row(r))
        d0.append(r["started_pct"] is not None and r["started_pct"] >= 90.0)
        d1.append(r["coverage_median"] is not None and r["coverage_median"] >= 0.90 and
                  r["accuracy_median_px"] is not None and r["accuracy_median_px"] <= 1.0)
        d2.append(r["stray_median"] is not None and r["stray_median"] <= 0.05 and r["quiet_pen_pct"] is not None and
                  r["quiet_pen_pct"] >= 95.0)
        d3.append(r["start_and_finish_pct"] is not None and r["start_and_finish_pct"] >= 90.0)
    L.append(f"D0 (starts: first press within 2 px of the start on >= 90% of strokes): {'PASS' if all(d0) else 'FAIL'} "
             f"{d0} (prediction 70%)")
    L.append(f"D1 (traces: median coverage >= 90%, median accuracy <= 1.0 px): {'PASS' if all(d1) else 'FAIL'} {d1} "
             f"(prediction 35%)")
    L.append(f"D2 (clean: median stray <= 5%, pen never down in >= 95% of stretches with no stroke): "
             f"{'PASS' if all(d2) else 'FAIL'} {d2} (prediction 50%)")
    L.append(f"D3 (starts within 2 px and finishes within 3 px on >= 90% of strokes): {'PASS' if all(d3) else 'FAIL'} "
             f"{d3} (prediction 30%)")
    L += ["", "By shape (coverage / accuracy px / start+finish %), seeds 1-3:"]
    for k in vd.SHAPES:
        L.append(f"  {k:9s} " + " | ".join(f"{r['by_shape'][k]['coverage']} / {r['by_shape'][k]['accuracy']} / "
                                          f"{r['by_shape'][k]['start_finish_pct']}" for r in rows))
    L += ["", "Diagnosis (draw_diag.py on the staged display, 40 fresh streams of 900 ticks a network):"]
    for s in (1, 2, 3):
        f = OUT / "test" / f"diag_s{s}.json"
        if f.exists():
            d = json.loads(f.read_text())
            L.append(f"  seed {s}: started {d['started']} of {d['strokes']} strokes; approach: speed "
                     f"{d['approach_speed_ratio_median']} of the teacher's, aim cosine {d['approach_cos_median']}, pen down "
                     f"{d['approach_pen_share']}; trace: {d['trace_ticks']} ticks, aim cosine {d['trace_cos_median']}, "
                     f"{d['trace_dist_median']} px off the path")
    for s in (1, 2, 3):
        f = OUT / "train" / f"draw_c_s{s}.json"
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

    # 1. the staged display, before and after the press
    bad_before = bad_after = centre_off = n_after = 0
    for i in range(50):
        w = StagedWorld(np.random.default_rng([41, i]))
        w.phase, w.timer = "idle", 1
        w.step(False, np.zeros(2), False, practice=False)
        f = w.render()
        g = w.guide
        x0, y0 = start_square(g.start)
        sq = np.zeros((vd.S, vd.S), dtype=bool)
        sq[max(y0, 0):y0 + ve.TS, max(x0, 0):x0 + ve.TS] = True
        cur = np.zeros((vd.S, vd.S), dtype=bool)
        cx, cy = int(round(w.pos[0])), int(round(w.pos[1]))
        cur[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = True
        want = np.full((vd.S, vd.S), vd.BG, dtype=np.float32)
        want[sq] = ve.TARGET
        want[cur] = vd.CURSOR
        bad_before += int(not np.array_equal(f, want))
        centre_off = max(centre_off, float(np.abs(np.array([x0, y0]) + (ve.TS - 1) / 2.0 - g.start).max()))
        for _ in range(400):                              # the teacher until the press
            w.step(practice=True)
            if w.phase != "approach" or w.guide is None:
                break
        if w.guide is None or w.phase != "trace":
            continue
        n_after += 1
        f = w.render()
        f10 = _DrawWorld.render(w)
        cur = np.zeros((vd.S, vd.S), dtype=bool)
        cx, cy = int(round(w.pos[0])), int(round(w.pos[1]))
        cur[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = True
        keep = ~sq & ~cur
        bad_after += int(not (np.array_equal(f[keep], f10[keep]) and np.all(f[sq & ~w.ink & ~cur] == ve.TARGET) and
                              np.all(f[cur] == vd.CURSOR)))
    say("1. staged display: before the press only the start square (and the pointer); after it V10's display plus "
        "the square", bad_before == 0 and bad_after == 0 and n_after >= 40 and centre_off <= 0.5,
        f"(50 strokes: {bad_before} wrong before; {n_after} pressed by the teacher, {bad_after} wrong after; square "
        f"centre at most {centre_off:.2f} px from the start)")
    # 2. the periphery when a stroke begins = a target of Y8's world appearing on the same pixels, nothing else
    same = other = n = 0
    for i in range(200):
        w = StagedWorld(np.random.default_rng([42, i]))
        w.phase, w.timer = "idle", 1
        r = ve.PRetina(1)
        r.reset(0, w.render())
        w.step(False, np.zeros(2), False, practice=False)
        on, off = r(w.render()[None])
        x0, y0 = start_square(w.guide.start)
        ew = ve.World(np.random.default_rng(0), "PF")      # Y8's world drawn with the same pointer and the target there
        ew.wins, ew.pos, ew.target = [], w.pos.copy(), np.array([float(x0), float(y0)])
        r2 = ve.PRetina(1)
        keep = ew.target
        ew.target = None
        r2.reset(0, ew.render())
        ew.target = keep
        on2, off2 = r2(ew.render()[None])
        n += 1
        same += int(np.array_equal(on, on2) and np.array_equal(off, off2))
        sqm = np.zeros((vd.S, vd.S), dtype=np.float32)
        sqm[max(y0, 0):y0 + ve.TS, max(x0, 0):x0 + ve.TS] = 1.0
        sqb = ve.PRetina.blocks(sqm[None])[0] > 0
        other += int(((on + off)[0][~sqb] > 0).any())
    say("2. the periphery at a new stroke: exactly a pointer target appearing there, nothing else fires",
        same == n and other == 0, f"({same} of {n} identical; {other} with pulses elsewhere)")
    # 3. the teacher in the loop with the staged display
    res = vd.run_bench(vd.oracle, B=60, T=1500)
    good = (res["coverage_median"] >= 0.98 and res["accuracy_median_px"] <= 0.5 and res["stray_median"] <= 0.01 and
            res["start_and_finish_pct"] == 100.0 and res["quiet_pen_pct"] == 100.0)
    say("3. teacher in the loop on the staged display", good,
        json.dumps({k: v for k, v in res.items() if k != "by_shape"}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test" / "teacher.json").write_text(json.dumps(vd.run_bench(vd.oracle, B=200, T=1500), indent=1))
    # 4. from PF, the pen lane at zero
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
    say("4. from PF, pen lane at zero: PF's move and velocity (float64), pen starting at -3", diff < 1e-9 and
        float((p2 + 3.0).abs().max()) < 1e-9, f"(largest difference {diff:.2e})")
    # 5. a few updates
    net = from_pf(1, dev)
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    pr = vd.Practice(8, 61)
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
    say("5. 4 updates of 8 x 128 ticks", all(math.isfinite(v) for v in losses),
        f"(losses {[round(v, 3) for v in losses]})")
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} draw(c) seed {o.seed} on {dev}", flush=True)
    net = None
    if o.cmd in ("train", "all"):
        net = train(o.seed, dev, o.updates)
    if o.cmd in ("test", "all"):
        test(o.seed, dev, net=net)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
