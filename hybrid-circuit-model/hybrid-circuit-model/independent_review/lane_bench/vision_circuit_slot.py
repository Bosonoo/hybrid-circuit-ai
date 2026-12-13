"""C2c: the circuit pointer with V9f's slot (13-14 December 2026).
Marks and predictions, written before this script existed: pass_marks_c2c_circuit_slot.txt.

C2b's circuit (vision_circuit_eye.py's PFC: layered.py's loop-free L2 layers) found 3.5-5% of targets, and c2b_diag.py
showed why: it sets off the right way but loses where the target is within a second, since its only memory is fading
capacitor charge. V9f's slot holds "where I'm going" explicitly (its GRUs came to rely on it). This run gives the same
circuit the slot: V9f's frozen 'where' front end of seed 1 sets the slot (V9f's rule: s > 0.9, more than 10 px from
the pointer's last 8 positions; emptied within 4 px of the pointer, after 150 ticks and at power-on), and its three
lanes reach the circuit as five more non-negative input currents: full, and the slot's offset from the pointer split
into its positive and negative parts in x and y (each halved, so in 0-1). Everything else is C2b's: Y8's practice and
DAgger recipe (the network driving with chance rising to 0.8 by update 1,000), layered.py's learning rate 0.02 on
Y8's cosine schedule, here over 1,500 updates, every one-tick step replayed from a recorded CUDA graph. Seed 1.
Tests: V9's fresh streams on time (E50) and Y8's bench (seed 7), as C2b.

usage (from lane_bench/):
  python -I -B -u vision_circuit_slot.py check
  python -I -B -u vision_circuit_slot.py train --seed 1 [--updates 1500]
  python -I -B -u vision_circuit_slot.py test --seed 1
  python -I -B -u vision_circuit_slot.py digest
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

import vision_circuit_eye as ce  # noqa: E402  (the circuit; patches vision_eye's network and state size)
import vision_eye as ve  # noqa: E402
import vision_eye_eval as ev  # noqa: E402
import vision_eye_slot as vs  # noqa: E402  (V9f's front end and slot)

OUT = HERE / "results" / "circuit_slot"
ARM = "PFCg"
N_SLOT_IN = 5
NC0 = ce.NC
ce.NC = NC0 + N_SLOT_IN
ce.STATE = ce.NC + 4 * ce.W + ce.N_OUT
ve.H = ce.STATE
_currents = ce.CircuitEye.currents
_n_inputs, _inputs = ve.n_inputs, ve.inputs


def currents(x):
    """PF lanes as in C2b, then the slot's three lanes as five non-negative currents."""
    base = _currents(x[..., :-3])
    s = x[..., -3:]
    full, dx, dy = s[..., 0:1], s[..., 1:2], s[..., 2:3]
    extra = torch.cat([full, dx.clamp(min=0.0) / 2.0, (-dx).clamp(min=0.0) / 2.0, dy.clamp(min=0.0) / 2.0,
                       (-dy).clamp(min=0.0) / 2.0], -1).clamp(0.0, 1.0)
    return torch.cat([base, extra], -1)


ce.CircuitEye.currents = staticmethod(currents)


def n_inputs(arm):
    return _n_inputs("PF") + 3 if arm == ARM else _n_inputs(arm)


def inputs(arm, frames, on, off, worlds):
    if arm == ARM:
        pf = _inputs("PF", frames, on, off, worlds)       # vision_eye_slot's inputs: keeps the pointer's trail too
        return np.concatenate([pf, vs.slot_lanes(on, off, worlds)], 1).astype(np.float32)
    return _inputs(arm, frames, on, off, worlds)


ve.n_inputs, ve.inputs = n_inputs, inputs


def make(seed, dev):
    net = ce.CircuitEye(seed, dev)
    net.arm = ARM
    return net


class GraphStep:
    """C2b's recorded one-tick step, for this network's lanes."""

    def __init__(self, net, B, dev):
        self.net, self.B = net, B
        self.x = torch.zeros(B, 1, ve.n_inputs(ARM), device=dev)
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
        x = torch.from_numpy(ve.inputs(ARM, frames, on, off, worlds)).to(dev)[:, None]
        lm, v, _, h[0] = gs(x, h[0])
        return lm[:, 0].double().cpu().numpy(), v[:, 0].double().cpu().numpy()
    return policy


def ckpt(seed):
    return ve.WORK / f"circuit_slot_s{seed}.pt"


def train(seed, dev, updates=1500, B=32, T=512, lr0=0.02, reset_p=0.05):
    vs.load_front(1, dev)
    torch.manual_seed(seed)
    net = make(seed, dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pr = ve.Practice(B, seed, ARM)
    gs = GraphStep(net, B, dev)
    h = torch.zeros(1, B, ce.STATE, device=dev)
    print(f"circuit pointer with the slot, s{seed}: {net.active_trainable():,} active trainable, {ve.n_inputs(ARM):,} "
          f"lanes in ({ce.NC:,} input currents); {updates} updates of {B} streams x {T} ticks, DAgger, lr {lr0}",
          flush=True)
    log, t0, recent = [], time.perf_counter(), []
    for u in range(updates):
        p_net = min(0.8, 0.8 * u / 1000)
        X, mv, vel, gz, reset = pr.window(T, reset_p if u else 1.0, gs, h, p_net)
        full = float(X[..., -3].mean())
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
            recent.append([float(l_move), float(l_vel), float(((lm > 0).float() == mv).float().mean()), full])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, move_loss=round(float(a[0]), 4), vel_loss=round(float(a[1]), 4),
                            move_right_pct=round(100 * float(a[2]), 2), slot_full_share=round(float(a[3]), 4),
                            s_per_update=round((time.perf_counter() - t0) / (u + 1), 2)))
            print(f"{time.strftime('%H:%M:%S')} PFCg s{seed} update {u + 1:5d}/{updates}  move {a[0]:.4f} "
                  f"({100 * a[2]:.2f}% right)  velocity {a[1]:.4f}  slot full on {100 * a[3]:.1f}% of ticks  "
                  f"{(time.perf_counter() - t0) / (u + 1):.2f} s/update", flush=True)
            if not math.isfinite(float(a[0])):
                print("loss not finite: stopping", flush=True)
                break
        if (u + 1) % 500 == 0:
            torch.save(dict(model=net.state_dict(), seed=seed, update=u + 1, log=log), ckpt(seed))
    secs = round(time.perf_counter() - t0, 1)
    torch.save(dict(model=net.state_dict(), seed=seed, update=updates, log=log), ckpt(seed))
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "train" / f"PFCg_s{seed}.json").write_text(json.dumps(dict(
        arm=ARM, seed=seed, active_trainable=net.active_trainable(), input_currents=ce.NC, updates=updates, streams=B,
        ticks=T, lr=lr0, seconds=secs, log=log), indent=1))
    print(f"trained in {secs:.0f} s", flush=True)


def test(seed, dev):
    vs.load_front(1, dev)
    net = make(seed, dev)
    net.load_state_dict(torch.load(ckpt(seed), map_location=dev, weights_only=False)["model"])
    net.eval()
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    streams = [(s, b) for s in ev.TEST_SEEDS for b in range(ev.PER_SEED)]
    t0 = time.perf_counter()
    res = ev.bench(graph_policy(GraphStep(net, len(streams), dev), dev), ARM, streams, "R0", "E50",
                   drop_seed=1000 * seed + ev.TEST_SEEDS[0])
    res.update(arm=ARM, net_seed=seed, rule="R0", cond="E50", bench_seeds=list(ev.TEST_SEEDS), streams=len(streams),
               run_seconds=round(time.perf_counter() - t0, 1))
    (OUT / "test" / f"PFCg_s{seed}_E50.json").write_text(json.dumps(res, indent=1))
    print(f"{time.strftime('%H:%M:%S')} [PFCg s{seed} E50] V2 {res['V2_hit_within_2s_pct']}  stop {res['stop_err_median_px']}"
          f"  V3 {res['V3_quiet_pct']}  {res['V2_median_ms']} ms  ({res['run_seconds']} s)", flush=True)
    s7 = [(7, b) for b in range(200)]
    res = ev.bench(graph_policy(GraphStep(net, len(s7), dev), dev), ARM, s7, "R0", "E50")
    res.update(arm=ARM, net_seed=seed, bench_seeds=[7], streams=200)
    (OUT / "test" / f"PFCg_s{seed}_seed7.json").write_text(json.dumps(res, indent=1))
    print(f"[PFCg s{seed} Y8 bench, seed 7] {json.dumps({k: res[k] for k in ev.STD_KEYS})}", flush=True)


def digest(seed=1):
    L = ["C2c, THE CIRCUIT POINTER WITH V9f'S SLOT (vision_circuit_slot.py; pass_marks_c2c_circuit_slot.txt). Seed 1, "
         "1,500 updates of C2b's recipe; V9's fresh streams on time (600 streams) and Y8's bench (seed 7)."]
    f = OUT / "test" / f"PFCg_s{seed}_E50.json"
    r = json.loads(f.read_text()) if f.exists() else None
    f7 = OUT / "test" / f"PFCg_s{seed}_seed7.json"
    r7 = json.loads(f7.read_text()) if f7.exists() else None
    tr = OUT / "train" / f"PFCg_s{seed}.json"
    t = json.loads(tr.read_text()) if tr.exists() else None
    c2b = HERE / "results" / "circuit_pointer_l2" / "train" / f"PFC_s{seed}.json"
    tb = {e["update"]: e for e in json.loads(c2b.read_text())["log"]} if c2b.exists() else {}
    if r:
        L.append(f"E50: V2 {r['V2_hit_within_2s_pct']}%, stop {r['stop_err_median_px']} px, V3 {r['V3_quiet_pct']}%, "
                 f"{r['V2_median_ms']} ms (C2b: 3.63%, 5.332 px, 84.08%)")
    if r7:
        L.append(f"Y8's bench: V2 {r7['V2_hit_within_2s_pct']}%, stop {r7['stop_err_median_px']} px, V3 {r7['V3_quiet_pct']}% "
                 f"(C2b: 3.8%, 6.338 px, 84.52%)")
    if t:
        L.append(f"training: {t['seconds']:.0f} s ({t['seconds'] / t['updates']:.2f} s an update); move loss / velocity loss, "
                 f"with the slot | C2b at the same update:")
        for e in t["log"]:
            if e["update"] in (300, 500, 1000, 1500):
                b = tb.get(e["update"], {})
                L.append(f"   {e['update']:5d}: {e['move_loss']} / {e['vel_loss']} (slot full {100 * e['slot_full_share']:.1f}%) "
                         f"| {b.get('move_loss')} / {b.get('vel_loss')}")
    last = t["log"][-1]["move_loss"] if t else None
    c1 = last is not None and last <= 0.35
    c2 = bool(r) and r["V2_hit_within_2s_pct"] is not None and r["V2_hit_within_2s_pct"] >= 80.0 and \
        r["stop_err_median_px"] is not None and r["stop_err_median_px"] <= 1.5
    c3 = bool(r) and r["V3_quiet_pct"] is not None and r["V3_quiet_pct"] >= 80.0
    L.append(f"C1 (learns with the slot): move loss at update 1,500 <= 0.35: {'PASS' if c1 else 'FAIL'} ({last}; "
             f"prediction 45%)")
    L.append(f"C2 (points): E50 V2 >= 80% and stop <= 1.5 px: {'PASS' if c2 else 'FAIL'} (prediction 35%)")
    L.append(f"C3 (keeps still): E50 V3 >= 80%: {'PASS' if c3 else 'FAIL'} (prediction 50%)")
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

    vs.load_front(1, dev)
    # 1. the currents: PF lanes as C2b, the slot as five non-negative currents
    g = torch.Generator(device="cpu").manual_seed(4)
    x = torch.rand(3, 2, ve.n_inputs(ARM), generator=g) * 2 - 1
    x[..., -3] = (x[..., -3] > 0).float()
    c = currents(x)
    same = torch.allclose(c[..., :NC0], _currents(x[..., :-3]))
    s = x[..., -3:]
    want = torch.stack([s[..., 0], s[..., 1].clamp(min=0) / 2, (-s[..., 1]).clamp(min=0) / 2, s[..., 2].clamp(min=0) / 2,
                        (-s[..., 2]).clamp(min=0) / 2], -1)
    say("1. the currents: PF lanes exactly as C2b's, the slot as full, +-x/2, +-y/2 (all 0-1)", same and
        torch.allclose(c[..., NC0:], want) and c.shape[-1] == ce.NC and float(c.min()) >= 0 and float(c.max()) <= 1,
        f"({c.shape[-1]} currents)")
    # 2. the recorded step = the plain forward
    net = make(1, dev)
    gs = GraphStep(net, 4, dev)
    he = hg = torch.zeros(1, 4, ce.STATE, device=dev)
    d = 0.0
    for _ in range(5):
        xx = torch.rand(4, 1, ve.n_inputs(ARM), generator=g).to(dev) * 0.5
        with torch.no_grad():
            me, ve_, _, he = net(xx, he, ckpt=False)
        mg, vg, _, hg = gs(xx, hg)
        d = max(d, float((me - mg).abs().max()), float((ve_ - vg).abs().max()), float((he - hg).abs().max()))
    say("2. the recorded one-tick step = the plain forward over 5 ticks", d < 1e-5, f"(largest difference {d:.2e})")
    # 3. practice: lanes are PF + slot, and the slot lanes are full x (slot - pointer)
    vs.STATS = dict(lanes=[])
    pr = ve.Practice(8, 3, ARM)
    X, mv, vel, gz, reset = pr.window(128, 1.0)
    lanes_ok = all(np.allclose(l, np.zeros(3) if sl is None else [1.0, sl[0] - hd[0], sl[1] - hd[1]], atol=1e-6)
                   for l, sl, hd in vs.STATS["lanes"])
    n_full = sum(1 for _, sl, _ in vs.STATS["lanes"] if sl is not None)
    vs.STATS = None
    say("3. practice lanes are PF's plus the slot's, and the slot lanes are full x (slot - pointer)",
        X.shape[-1] == ve.n_inputs(ARM) and lanes_ok and n_full > 0, f"({X.shape[-1]} lanes; slot full on {n_full} of "
        f"{len(X) * X.shape[1]} stream-ticks)")
    # 4. one update with the recorded step, and the bench
    net2 = make(1, dev)
    opt2 = torch.optim.Adam(net2.parameters(), lr=0.02)
    pr2 = ve.Practice(32, 1, ARM)
    gs2 = GraphStep(net2, 32, dev)
    h = torch.zeros(1, 32, ce.STATE, device=dev)
    t0 = time.perf_counter()
    X, mv, vel, gz, reset = pr2.window(512, 1.0, gs2, h, 0.5)
    t1 = time.perf_counter()
    X, mv, vel, gz = (torch.from_numpy(z).to(dev) for z in (X, mv, vel, gz))
    loss, _, _, _, _, _ = ve.loss_of(net2, X, mv, vel, gz, h)
    opt2.zero_grad(set_to_none=True)
    loss.backward()
    opt2.step()
    torch.cuda.synchronize()
    st = [(9, b) for b in range(8)]
    rb = ev.bench(graph_policy(GraphStep(net2, 8, dev), dev), ARM, st, "R0", "E50", T=200)
    say("4. one practice update of 32 x 512 ticks with the recorded step; the bench runs",
        math.isfinite(float(loss.detach())), f"(loss {float(loss.detach()):.3f}; rollout {t1 - t0:.1f} s, learning "
        f"{time.perf_counter() - t1:.1f} s; bench V2 {rb['V2_hit_within_2s_pct']})")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "train", "test", "digest"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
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
    print(f"{time.strftime('%H:%M:%S')} {o.cmd} PFCg seed {o.seed} on {dev}", flush=True)
    if o.cmd == "train":
        train(o.seed, dev, o.updates)
    else:
        test(o.seed, dev)
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
