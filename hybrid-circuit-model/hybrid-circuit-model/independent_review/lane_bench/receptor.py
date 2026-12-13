"""Receptor bank and cell settings: B2 of proposal_before_v1.md (11 December 2026).
Marks and predictions, written before this script ran: pass_marks_receptor.txt.

The question: is the circuit's gap to a same-size GRU on squeezed inputs (one lane carrying a symbol by its level or
its pulse length, four shared on/off lanes), on typing at its own pace and on the pointer at unseen positions, a matter
of the cell's settings, or of the cell? One cause is likely for the level code: a node reaches the others only
through its own gate signals, and lane_bench.CircuitNet gives each node two, so a lane carrying 8 levels reaches the
inner points through two steep sigmoids.

Arms (lane_bench.CircuitNet's equations and exact stepping, step 1's fixed start and recipe):
  0    the bench's circuit as it is: two gate signals a node (rising, gain 6-12, threshold 0.45-0.78; falling, gain
       6-12, threshold 0.22-0.55), 256 inner points
  RB   receptor bank: each input lane also drives 8 rising gate signals, thresholds 0.0625 to 0.9375, gain 12;
       inner and output points listen to them. In hardware: a row of 8 comparators per wire. 256 inner points, as
       the proposal says, so the bank's links come on top (3% more links on e2.level, 133% more on e6).
  RBm  RB with fewer inner points, so that its links match arm 0's within 2% (run where RB adds over 20%: e4, e6)
  G4   four gate signals a node (two rising banks and two falling banks, thresholds drawn as arm 0's), with fewer
       inner points so that its links match arm 0's within 2%
  SG   soft gains: every gate gain started at 2-4 instead of 6-12, thresholds as arm 0's, 256 inner points

usage:
  python -I -B -u receptor.py selftest
  python -I -B -u receptor.py <run> --arm 0|RB|RBm|G4|SG [--seed 1] [--updates 1500] [--out folder] [--threads 2]
  <run>: e2.level e2.pulse e2.binary e2.labelled e4 e6 (step1.py's names)

lane_bench.py, recipe.py and step1.py are imported, not changed.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402  (puts the project on the path)
import recipe as rc  # noqa: E402
import step1 as s1  # noqa: E402
from lane_bench import _logit  # noqa: E402
from model.circuit import K_MAX  # noqa: E402
from model.gpu_circuit import GateCircuit, _TINY  # noqa: E402

ARMS = ("0", "RB", "RBm", "G4", "SG")
MATCHED = ("RBm", "G4")                                       # arms whose inner points are cut to match arm 0's links
RUNS = ("e2.level", "e2.pulse", "e2.binary", "e2.labelled", "e4", "e6")
R_BANK = 8
BASE_HID = 256


def layout(arm):
    """(gate signals per node, receptor gates per input lane, gain low, gain span)."""
    return (4 if arm == "G4" else 2), (R_BANK if arm in ("RB", "RBm") else 0), (2.0 if arm == "SG" else 6.0), \
        (2.0 if arm == "SG" else 6.0)


def links_for(arm, n_in, n_hid, n_out):
    """The link count ArmNet reports (2 x mask entries + 2 x nodes), worked out without building it."""
    gpn, R, _, _ = layout(arm)
    h1 = n_in + n_hid
    N = h1 + n_out
    entries = n_hid * (gpn * h1 + R * n_in) + n_out * (gpn * N + R * n_in)
    return 2 * entries + 2 * N


def match_hid(arm, n_in, n_out, hid=BASE_HID):
    """Inner points for arm, so that its links are closest to arm 0's at `hid` inner points."""
    target = links_for("0", n_in, hid, n_out)
    best = min(range(8, hid + 1), key=lambda h: abs(links_for(arm, n_in, h, n_out) - target))
    return best, links_for(arm, n_in, best, n_out), target


class ArmNet(lb.CircuitNet):
    """lane_bench.CircuitNet with a general gate layout. With arm '0' its numbers are CircuitNet's exactly: the same
    random draws in the same order. RB's extra columns are drawn afterwards from a generator of their own, so its
    other numbers are arm 0's too."""

    def __init__(self, n_in, n_hid, n_out, seed, dev, lit=1.0, arm="0"):
        nn.Module.__init__(self)
        assert arm in ARMS
        self.arm = arm
        gpn, R, g_lo, g_span = layout(arm)
        N = n_in + n_hid + n_out
        D0 = gpn * N
        D = D0 + R * n_in
        self.n_in, self.n_hid, self.n_out, self.N, self.gpn, self.D = n_in, n_hid, n_out, N, gpn, D
        self.gemm_dtype = torch.float32
        cap_min, cap_max = 0.002, 2.0
        self._log_span = math.log(cap_max / cap_min)
        g = torch.Generator(device=dev).manual_seed(seed)
        h0, h1 = n_in, n_in + n_hid
        gate_node = np.concatenate([np.tile(np.arange(N), gpn), np.repeat(np.arange(n_in), R)]).astype(np.int64)

        mask = torch.zeros(N, D, device=dev, dtype=torch.float32)
        for k in range(gpn):                    # inner points listen to the input wires and to each other, every bank
            mask[h0:h1, k * N:k * N + h1] = 1.0
        if R:
            mask[h0:h1, D0:] = 1.0              # ... and to the receptor bank
        mask[h1:, :] = 1.0                      # output points listen to everything
        self.gc = GateCircuit(N, gate_node, cap_min=cap_min, cap_max=cap_max, weight_dtype=torch.float32).to(dev)
        self.gc.mask_up = mask
        self.gc.mask_dn = mask
        self.register_buffer("gidx", torch.as_tensor(gate_node, device=dev))
        self.in_gain = nn.Parameter(torch.tensor(_logit(0.5 / K_MAX), dtype=torch.float64, device=dev))
        self.beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float64, device=dev))

        with torch.no_grad():                   # starting values as lane_bench.CircuitNet (exp6 cmos_multigate)
            base = mask[:, :D0]
            fan_in = base.sum(dim=1).clamp_min(1.0)
            target_p = (1.0 / (0.3 * fan_in)).clamp(1e-5, 0.5)
            row_mean = torch.log(target_p / (1.0 - target_p)).unsqueeze(1)
            wu = row_mean + torch.randn(N, D0, generator=g, device=dev, dtype=torch.float32)
            wd = row_mean + torch.randn(N, D0, generator=g, device=dev, dtype=torch.float32)
            p_in = min(0.3, 0.3 / lit) * (2.0 / gpn)          # G4: the input drive split over two rising banks
            in_mean = _logit(p_in)
            rising = [k for k in range(gpn) if k % 2 == 0]       # banks 0, 2: rising; 1, 3: falling
            for k in rising:
                cols = slice(k * N, k * N + n_in)
                wu[:, cols] = in_mean + torch.randn(N, n_in, generator=g, device=dev, dtype=torch.float32)
                wd[:, cols] = in_mean + torch.randn(N, n_in, generator=g, device=dev, dtype=torch.float32)

            def rnd(n=N):
                return torch.rand(n, generator=g, device=dev, dtype=torch.float64)

            a = torch.zeros(D, dtype=torch.float64, device=dev)
            b = torch.zeros(D, dtype=torch.float64, device=dev)
            for k in range(gpn):
                if k % 2 == 0:
                    gain, thr = g_lo + g_span * rnd(), 0.45 + 0.33 * rnd()
                else:
                    gain, thr = -(g_lo + g_span * rnd()), 0.22 + 0.33 * rnd()
                a[k * N:(k + 1) * N] = gain
                b[k * N:(k + 1) * N] = -gain * thr

            self.gc.w_bias.fill_(_logit(0.02))
            self.gc.w_leak.fill_(_logit(0.02))
            self.gc.w_bias[:n_in].fill_(-12.0)
            self.gc.w_leak[:n_in].fill_(0.0)

            C_t = torch.empty(N, device=dev, dtype=torch.float64)
            C_t[:n_in] = 0.0025
            C_t[h0:h1] = torch.exp(math.log(0.003) + rnd(n_hid) * math.log(1.8 / 0.003))   # 3 ms to 1.8 s
            C_t[h1:] = 0.012
            u = (torch.log(C_t.clamp(cap_min * 1.02, cap_max * 0.98) / cap_min) / self._log_span).clamp(1e-5, 1.0 - 1e-5)
            self.gc.c.copy_(torch.log(u / (1.0 - u)))

            if R:                                                # the receptor bank, drawn last
                g2 = torch.Generator(device=dev).manual_seed(seed + 31337)
                bank_mean = _logit(min(0.3, 0.3 / lit) * 2.0 / R)   # the bank as a whole starts as strong as one lane
                wu_b = bank_mean + torch.randn(N, R * n_in, generator=g2, device=dev, dtype=torch.float32)
                wd_b = bank_mean + torch.randn(N, R * n_in, generator=g2, device=dev, dtype=torch.float32)
                wu = torch.cat([wu, wu_b], dim=1)
                wd = torch.cat([wd, wd_b], dim=1)
                thr_b = torch.tensor([(k + 0.5) / R for k in range(R)], dtype=torch.float64, device=dev).repeat(n_in)
                a[D0:] = 12.0
                b[D0:] = -12.0 * thr_b
            self.gc.w_up.copy_(wu)
            self.gc.w_dn.copy_(wd)
            self.gc.a.copy_(a)
            self.gc.b.copy_(b)

        self.links = int(2 * mask.sum().item() + 2 * N)
        self.rest = None
        self.P = self.k = self.bt = None

    def one_pass_fast(self, P, v_gates, v, I, k):
        """CircuitNativeLM.one_pass_fast with the gate signals read through gidx (the same numbers for arm 0)."""
        vg = v_gates.index_select(1, self.gidx)
        s = torch.sigmoid(torch.addcmul(P.b, P.a, vg))
        if P.W.dtype == v.dtype:
            G = s @ P.W.T + P.g0
        else:
            G = (s.to(P.W.dtype) @ P.W.T).to(v.dtype) + P.g0
        up = G[:, :self.N]
        total = (up + G[:, self.N:]).clamp_min(_TINY)
        drive = up + I
        return torch.addcmul(v, torch.expm1(total * k), drive / total - v, value=-1.0)


def mark_value(run, final):
    """The score each mark is about, read as step1_digest.py reads it."""
    if run == "e6":
        return final["unseen_cells"]["on_target_pct"]
    if run == "e4":
        return final["test"]["4"]["words_right_pct"]
    return final["test"]["3"]["words_right_pct"]


def build(run, arm, seed, dev, hid=BASE_HID):
    exp, sub, name, make = s1.maker(run, dev)
    torch.manual_seed(seed)                                   # the same order of events as step1.build
    task = make()
    n_hid = match_hid(arm, task.n_in, task.n_out, hid)[0] if arm in MATCHED else hid
    net = ArmNet(task.n_in, n_hid, task.n_out, seed, dev, lit=task.lit, arm=arm)
    return exp, sub, name, task, net, n_hid


# ------------------------------------------------------------------------------------ selftest
def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cpu"
    for run in RUNS:
        # 1. arm 0 equals lane_bench.CircuitNet exactly, before and after 20 updates of step 1's recipe
        nets, curves = [], []
        for which in ("bench", "arm0"):
            exp, sub, name, make = s1.maker(run, dev)
            torch.manual_seed(1)
            task = make()
            if which == "bench":
                net = lb.CircuitNet(task.n_in, 48, task.n_out, 1, dev, lit=task.lit)
            else:
                net = ArmNet(task.n_in, 48, task.n_out, 1, dev, lit=task.lit, arm="0")
            if not nets:
                start = [p.detach().clone() for p in net.parameters()]
            else:
                same0 = all(torch.equal(p, q) for p, q in zip(start, net.parameters()))
                check(f"{run:12s} arm 0 starts as CircuitNet", same0)
                check(f"{run:12s} arm 0 masks and links as CircuitNet",
                      torch.equal(net.gc.mask_up, nets[0].gc.mask_up) and net.size() == nets[0].size(),
                      f"links {net.size():,}")
            a = s1.recipe_args(run, 1, 20, "rest", 48, 32, 10, dev)
            curve, _, _, _, _ = rc.train(net, task, a, lambda m: None)
            nets.append(net)
            curves.append(curve)
        worst = max(float((p.detach().double() - q.detach().double()).abs().max())
                    for p, q in zip(nets[0].parameters(), nets[1].parameters()))
        same = all(x["loss"] == y["loss"] for x, y in zip(curves[0], curves[1]))
        check(f"{run:12s} arm 0 trains as CircuitNet (20 updates)", worst == 0.0 and same, f"largest difference {worst:.1e}")

        # 2. RB: its other numbers are arm 0's; with the bank shut its step is arm 0's; the bank's thresholds
        _, _, _, task, _, _ = build(run, "0", 1, dev, hid=48)
        n0 = ArmNet(task.n_in, 48, task.n_out, 1, dev, lit=task.lit, arm="0")
        nb = ArmNet(task.n_in, 48, task.n_out, 1, dev, lit=task.lit, arm="RB")
        D0 = n0.D
        base_same = (torch.equal(nb.gc.w_up[:, :D0], n0.gc.w_up) and torch.equal(nb.gc.w_dn[:, :D0], n0.gc.w_dn)
                     and torch.equal(nb.gc.a[:D0], n0.gc.a) and torch.equal(nb.gc.b[:D0], n0.gc.b)
                     and torch.equal(nb.gc.c, n0.gc.c))
        check(f"{run:12s} RB's other numbers are arm 0's", base_same)
        thr = (-nb.gc.b[D0:] / nb.gc.a[D0:]).view(task.n_in, R_BANK)[0]
        check(f"{run:12s} RB thresholds 0.0625..0.9375", torch.allclose(thr, torch.tensor([(k + 0.5) / 8 for k in range(8)],
                                                                                        dtype=thr.dtype)))
        with torch.no_grad():
            nb.gc.w_up[:, D0:] = -60.0
            nb.gc.w_dn[:, D0:] = -60.0
        v = torch.rand(3, n0.N, dtype=torch.float64)
        I = torch.zeros_like(v)
        I[:, :task.n_in] = torch.rand(3, task.n_in, dtype=torch.float64)
        n0.gemm_dtype = nb.gemm_dtype = torch.float64     # so that the bank's extra (shut) columns cannot change the
        P0, Pb = n0.physical_fast(torch.float64), nb.physical_fast(torch.float64)   # order of float32 sums
        d = float((n0.step_exact(P0, v, I, 0.005) - nb.step_exact(Pb, v, I, 0.005)).abs().max())
        check(f"{run:12s} RB with its bank shut steps as arm 0", d < 1e-9, f"difference {d:.1e} V")

        # 3. link matching
        for arm in MATCHED:
            h, lk, target = match_hid(arm, task.n_in, task.n_out)
            net = ArmNet(task.n_in, h, task.n_out, 1, dev, lit=task.lit, arm=arm)
            rel = abs(net.size() - target) / target
            check(f"{run:12s} {arm} links match arm 0 within 2%", rel <= 0.02 and net.size() == lk,
                  f"{h} inner points, {net.size():,} links against {target:,} ({100 * rel:.2f}%)")

    # 4. the bank turns a level into a row of switches (thresholds in order)
    _, _, _, task, net, _ = build("e2.level", "RB", 1, dev, hid=48)
    P = net.physical_fast(torch.float64)
    lv = torch.linspace(0.125, 1.0, 8, dtype=torch.float64)
    vg = torch.zeros(8, net.N, dtype=torch.float64)
    vg[:, 0] = lv
    s = torch.sigmoid(P.b + P.a * vg.index_select(1, net.gidx))[:, net.gpn * net.N:net.gpn * net.N + R_BANK]
    on = (s > 0.5).sum(1).tolist()
    check("bank: level k opens the k lowest receptors", on == list(range(1, 9)), f"open per level {on}")

    # 5. SG: thresholds are arm 0's, gains 2-4
    _, _, _, task, n0, _ = build("e2.level", "0", 1, dev, hid=48)
    _, _, _, _, ns, _ = build("e2.level", "SG", 1, dev, hid=48)
    thr0, thrs = -n0.gc.b / n0.gc.a, -ns.gc.b / ns.gc.a
    check("SG: thresholds are arm 0's, gains 2-4", torch.allclose(thr0, thrs) and float(ns.gc.a.abs().max()) <= 4.0
          and float(ns.gc.a.abs().min()) >= 2.0)
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------ one run
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        torch.set_num_threads(2)
        sys.exit(selftest())
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=RUNS)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="")
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    dev = "cpu"
    out_dir = Path(o.out) if o.out else HERE / "results" / "receptor"
    out_dir.mkdir(parents=True, exist_ok=True)

    def say(msg):
        print(msg, flush=True)

    exp, sub, name, task, net, n_hid = build(o.run, o.arm, o.seed, dev)
    a = s1.recipe_args(o.run, o.seed, o.updates, "rest", n_hid, 128, 100, dev)
    say(f"[{o.run} arm {o.arm} s{o.seed}] lanes in {task.n_in}, out {task.n_out}, inner points {n_hid}, "
        f"links {net.size():,}, gate signals {net.D}, {o.updates} updates, fixed start")
    t0 = time.time()
    curve, secs, params, avg, trace = rc.train(net, task, a, say)
    final = task.final_eval(net)
    with rc.swapped(net, params, avg, refresh=False):
        final_avg = task.final_eval(net)
    res = dict(script="receptor.py", run=o.run, arm=o.arm, seed=o.seed, updates=o.updates, batch=128, start="rest",
               inner_points=n_hid, links=net.size(), gate_signals=net.D, lanes_in=task.n_in, lanes_out=task.n_out,
               seconds=round(secs, 1), mark_value=mark_value(o.run, final), mark_value_avg=mark_value(o.run, final_avg),
               curve=curve, final=final, final_avg=final_avg, trace=trace, threads=o.threads,
               torch=torch.__version__, wall_seconds=round(time.time() - t0, 1))
    path = out_dir / f"{o.run}_{o.arm}_s{o.seed}{'' if o.updates == 1500 else f'_u{o.updates}'}.json"
    path.write_text(json.dumps(res), encoding="utf-8")
    say(f"  => [{o.run} arm {o.arm} s{o.seed}] {secs:.0f}s mark value {res['mark_value']} (averaged weights "
        f"{res['mark_value_avg']})")
    say("exit=0")


if __name__ == "__main__":
    main()
