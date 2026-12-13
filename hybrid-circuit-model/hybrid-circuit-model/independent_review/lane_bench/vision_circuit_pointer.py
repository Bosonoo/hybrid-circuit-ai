"""C2b: the circuit pointer on the layered two-gate engine, seed 1 (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_c2b_pointer.txt (6:52 am Sydney time).

vision_circuit_eye.py's arm PFC, unchanged (layered.py's L2 layers on Y8's PF lanes), trained with Y8's full recipe
(3,000 updates, the network driving with chance rising to 0.8 by update 1,000) at layered.py's learning rate 0.02 on
Y8's cosine schedule. For speed, every one-tick step in practice and tests is replayed from a recorded CUDA graph of
the same forward function. Tests: Y8's bench (seed 7) and V9's fresh streams (seeds 9-11) under V9's six screen
conditions, through vision_eye_eval.py's bench.

usage (from lane_bench/):
  python -I -B -u vision_circuit_pointer.py check
  python -I -B -u vision_circuit_pointer.py train --seed 1 [--updates 3000]
  python -I -B -u vision_circuit_pointer.py test --seed 1
  python -I -B -u vision_circuit_pointer.py digest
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

import vision_circuit_eye as ce  # noqa: E402  (arm PFC; patches vision_eye's EyeNet, H, lanes)
import vision_eye as ve  # noqa: E402
import vision_eye_eval as ev  # noqa: E402

OUT = HERE / "results" / "circuit_pointer_l2"


class GraphStep:
    """The circuit's one-tick step for a fixed number of streams, recorded once as a CUDA graph and replayed.
    Same call shape as the network: (x (B, 1, lanes), h (1, B, STATE)) -> (move, velocity, None, new h)."""

    def __init__(self, net, B, dev):
        self.net, self.B = net, B
        self.x = torch.zeros(B, 1, ve.n_inputs("PF"), device=dev)
        self.h = torch.zeros(1, B, ce.STATE, device=dev)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                net(self.x, self.h, ckpt=False)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            self.out = net(self.x, self.h, ckpt=False)

    @torch.no_grad()
    def __call__(self, x, h, ckpt=None):
        self.x.copy_(x)
        self.h.copy_(h)
        self.graph.replay()
        m, v, _, hn = self.out
        return m.clone(), v.clone(), None, hn.clone()


def graph_policy(gs, dev):
    h = [torch.zeros(1, gs.B, ce.STATE, device=dev)]

    @torch.no_grad()
    def policy(frames, on, off, worlds):
        x = torch.from_numpy(ve.inputs("PFC", frames, on, off, worlds)).to(dev)[:, None]
        lm, v, _, h[0] = gs(x, h[0])
        return lm[:, 0].double().cpu().numpy(), v[:, 0].double().cpu().numpy()
    return policy


def ckpt_path(seed):
    return ve.WORK / f"circuit_pointer_l2_s{seed}.pt"


def train(seed, dev, updates=3000, B=32, T=512, lr0=0.02, reset_p=0.05):
    torch.manual_seed(seed)
    net = ce.CircuitEye(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = ve.Practice(B, seed, "PFC")
    gs = GraphStep(net, B, dev)
    h = torch.zeros(1, B, ce.STATE, device=dev)
    print(f"circuit pointer PFC s{seed}: {net.active_trainable():,} active trainable; {updates} updates of {B} streams x "
          f"{T} ticks, DAgger, lr {lr0}, one-tick steps from a recorded graph", flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000)
        X, mv, vel, gz, reset = pr.window(T, reset_p if u else 1.0, gs, h, p_net)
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
                            move_right_pct=round(100 * float(a[2]), 2),
                            s_per_update=round((time.perf_counter() - t0) / (u + 1), 2)))
            print(f"{time.strftime('%H:%M:%S')} PFC s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  {(time.perf_counter() - t0) / (u + 1):.2f} s/update",
                  flush=True)
        if (u + 1) % 500 == 0:
            torch.save(dict(model=net.state_dict(), seed=seed, update=u + 1, log=log), ckpt_path(seed))
    secs = round(time.perf_counter() - t0, 1)
    ve.WORK.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), seed=seed, update=updates, log=log), ckpt_path(seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"PFC_s{seed}.json").write_text(json.dumps(dict(
        arm="PFC", seed=seed, active_trainable=net.active_trainable(), updates=updates, streams=B, ticks=T, lr=lr0,
        seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)


def test(seed, dev):
    saved = torch.load(ckpt_path(seed), map_location=dev, weights_only=False)
    net = ce.CircuitEye(seed, dev)
    net.load_state_dict(saved["model"])
    net.eval()
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    gs = GraphStep(net, len(streams), dev)
    for cond in ev.CONDS:
        t0 = time.perf_counter()
        res = ev.bench(graph_policy(gs, dev), "PFC", streams, "R0", cond, drop_seed=1000 * seed + ev.TEST_SEEDS[0])
        res.update(arm="PFC", net_seed=seed, rule="R0", cond=cond, bench_seeds=list(ev.TEST_SEEDS),
                   streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
        (OUT / "test" / f"PFC_s{seed}_R0_{cond}.json").write_text(json.dumps(res, indent=1))
        print(f"{time.strftime('%H:%M:%S')} [PFC s{seed} {cond}] V2 {res['V2_hit_within_2s_pct']}  stop "
              f"{res['stop_err_median_px']}  V3 {res['V3_quiet_pct']}  {res['V2_median_ms']} ms  ({res['run_seconds']} s)",
              flush=True)
    s7 = [(7, b) for b in range(200)]
    gs7 = GraphStep(net, len(s7), dev)
    res = ev.bench(graph_policy(gs7, dev), "PFC", s7, "R0", "E50")
    res.update(arm="PFC", net_seed=seed, bench_seeds=[7], streams=200)
    (OUT / "test" / f"PFC_s{seed}_seed7.json").write_text(json.dumps(res, indent=1))
    print(f"[PFC s{seed} Y8 bench, seed 7] {json.dumps({k: res[k] for k in ev.STD_KEYS})}", flush=True)


def digest(seed=1):
    L = ["C2b, THE CIRCUIT POINTER ON THE LAYERED TWO-GATE ENGINE (vision_circuit_pointer.py; pass_marks_c2b_pointer.txt).",
         f"Seed {seed}: vision_circuit_eye.py's PFC, Y8's full recipe at layered.py's learning rate. Against Y8's PF seed 1 "
         "on the same streams (V9's fresh streams, bench seeds 9-11, 600 streams; move read as trained).",
         "cond    | circuit: V2%   stop px  V3%    ms    | PF: V2%   stop px  V3%"]
    rows = {}
    for cond in ev.CONDS:
        f = OUT / "test" / f"PFC_s{seed}_R0_{cond}.json"
        x = json.loads(f.read_text()) if f.exists() else None
        p = ev.load("test", "PF", 1, "R0", cond, ev.OUT)
        rows[cond] = (x, p)
        if x is None:
            L.append(f"{cond:7s} | missing")
            continue
        L.append(f"{cond:7s} | {x['V2_hit_within_2s_pct']!s:>6}  {x['stop_err_median_px']!s:>6}   {x['V3_quiet_pct']!s:>6} "
                 f"{x['V2_median_ms']!s:>6} | " + (f"{p['V2_hit_within_2s_pct']:6.2f}  {p['stop_err_median_px']!s:>6}   "
                                                   f"{p['V3_quiet_pct']:6.2f}" if p else "missing"))
    x, p = rows["E50"]
    cp1 = (x is not None and (x["V2_hit_within_2s_pct"] or 0) >= 90.0 and x["stop_err_median_px"] is not None and
           x["stop_err_median_px"] <= 1.0 and (x["V3_quiet_pct"] or 0) >= 85.0)
    cp2 = x is not None and p is not None and (x["V2_hit_within_2s_pct"] or 0) >= p["V2_hit_within_2s_pct"] - 5.0
    L.append(f"CP1b (on time: V2 >= 90%, stop <= 1.0 px, V3 >= 85%): {'PASS' if cp1 else 'FAIL'} (prediction 40%)")
    L.append(f"CP2b (V2 within 5 points of PF's {p['V2_hit_within_2s_pct'] if p else None}%): "
             f"{'PASS' if cp2 else 'FAIL'} (prediction 30%)")
    f7 = OUT / "test" / f"PFC_s{seed}_seed7.json"
    y8 = HERE / "results" / "eye" / "test" / "PF_s1.json"
    if f7.exists():
        a = json.loads(f7.read_text())
        b = json.loads(y8.read_text()) if y8.exists() else {}
        L.append(f"Y8's bench (seed 7, 200 streams): circuit V2 {a['V2_hit_within_2s_pct']}%, stop {a['stop_err_median_px']} px, "
                 f"V3 {a['V3_quiet_pct']}% | PF seed 1: V2 {b.get('V2_hit_within_2s_pct')}%, stop "
                 f"{b.get('stop_err_median_px')} px, V3 {b.get('V3_quiet_pct')}%")
    ft = OUT / "train" / f"PFC_s{seed}.json"
    pf = HERE / "results" / "eye" / "train" / "PF_s1.json"
    if ft.exists():
        tr = json.loads(ft.read_text())
        c = {e["update"]: e for e in tr["log"]}
        q = {e["update"]: e for e in json.loads(pf.read_text())["log"]} if pf.exists() else {}
        L.append(f"training: {tr['seconds']:.0f} s ({tr['seconds'] / tr['updates']:.2f} s an update); move loss / velocity "
                 "loss, circuit | PF:")
        for u in (300, 1000, 1500, 2000, 2500, 3000):
            if u in c:
                L.append(f"  {u:5d}: {c[u]['move_loss']} / {c[u]['vel_loss']} | "
                         f"{q.get(u, {}).get('move_loss')} / {q.get(u, {}).get('vel_loss')}")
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

    net = ce.CircuitEye(1, dev)
    g = torch.Generator(device="cpu").manual_seed(4)

    def lanes(B):
        x = torch.zeros(B, 1, ve.n_inputs("PF"))
        x[..., :ce.P2] = torch.randint(0, 5, (B, 1, ce.P2), generator=g).float() * (torch.rand(B, 1, ce.P2, generator=g) < 0.05)
        x[..., ce.P2:ce.P2 + 2] = torch.rand(B, 1, 2, generator=g) * 2 - 1
        x[..., ce.P2 + 2:] = torch.rand(B, 1, ve.FV * ve.FV, generator=g) * 0.9 - 0.45
        return x.to(dev)

    gs = GraphStep(net, 4, dev)

    def compare(n):
        he = hg = torch.zeros(1, 4, ce.STATE, device=dev)
        d = 0.0
        for _ in range(n):
            x = lanes(4)
            with torch.no_grad():
                me, ve_, _, he = net(x, he, ckpt=False)
            mg, vg, _, hg = gs(x, hg)
            d = max(d, float((me - mg).abs().max()), float((ve_ - vg).abs().max()), float((he - hg).abs().max()))
        return d
    d1 = compare(5)
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    xx = torch.cat([lanes(4) for _ in range(6)], 1)
    m, v, _, _ = net(xx, None)
    (m.pow(2).mean() + v.pow(2).mean()).backward()
    opt.step()
    d2 = compare(5)
    say("1. recorded one-tick step = plain forward over 5 ticks, before and after a learning step", d1 < 1e-5 and d2 < 1e-5,
        f"(largest differences {d1:.2e} and {d2:.2e})")
    st = [(9, b) for b in range(8)]
    a = ev.bench(ev.logit_policy(net, dev, 8), "PFC", st, "R0", "E50", T=200)
    b = ev.bench(graph_policy(GraphStep(net, 8, dev), dev), "PFC", st, "R0", "E50", T=200)
    say("2. the bench with the recorded step = the bench with the plain forward (8 streams x 200 ticks)",
        all(a[k] == b[k] for k in ev.STD_KEYS), json.dumps({k: (a[k], b[k]) for k in ev.STD_KEYS}))
    net2 = ce.CircuitEye(1, dev)
    opt2 = torch.optim.Adam(net2.parameters(), lr=0.02)
    pr = ve.Practice(32, 1, "PFC")
    gs2 = GraphStep(net2, 32, dev)
    h = torch.zeros(1, 32, ce.STATE, device=dev)
    t0 = time.perf_counter()
    X, mv, vel, gz, reset = pr.window(512, 1.0, gs2, h, 0.5)
    t1 = time.perf_counter()
    X, mv, vel, gz = (torch.from_numpy(z).to(dev) for z in (X, mv, vel, gz))
    loss, _, _, _, _, hn = ve.loss_of(net2, X, mv, vel, gz, h)
    opt2.zero_grad(set_to_none=True)
    loss.backward()
    opt2.step()
    torch.cuda.synchronize()
    say("3. one practice update of 32 x 512 ticks with the recorded step", math.isfinite(float(loss.detach())),
        f"(loss {float(loss.detach()):.3f}; rollout {t1 - t0:.1f} s, learning {time.perf_counter() - t1:.1f} s)")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "test", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=0)
    o = ap.parse_args()
    if o.threads:
        torch.set_num_threads(o.threads)
    dev = "cuda"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        digest(o.seed)
        return 0
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} PFC seed {o.seed} on {dev}", flush=True)
    if o.cmd == "train":
        train(o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
