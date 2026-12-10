"""Hold points: a capacitor behind a switch, on the store-and-read-back task (10 December 2026).
Marks and predictions, written before this script: pass_marks_hold_points.txt.

16 ordinary inner points plus 16 hold points. A hold point hears the input lanes and the inner points through links
that all pass through its own switch, a conductance multiplied by sigmoid(a_s * v_c + b_s), where v_c is the voltage
of the inner point wired to the switch (inner point j drives hold point j's switch). Its leak is fixed and tiny, so
with the switch off it keeps its voltage. The readout points hear the inner and hold points. The task, practice and
scoring are memory_density.py's, unchanged.

usage:
  python -I -B -u hold_points.py <hold|plain> --load 16 [--noise 0.01] [--seed 1] [--updates 4000] [--threads 1]
  python -I -B -u hold_points.py selftest
  python -I -B -u hold_points.py timing
  python -I -B    hold_points.py digest [folder]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402
import memory_density as md  # noqa: E402
from exp.exp6_circuit_native_architectures import _TINY  # noqa: E402

INNER, HOLD = 16, 16
HOLD_LEAK = 6e-5          # fixed leak of a hold point, up and down alike: it drifts toward 0.5 V
HOLD_C = 0.012            # a hold point's starting capacitance (learned afterwards, as every point's is)
OUT = HERE / "results" / "hold_points"
PLAIN16 = HERE / "results" / "memory_density"


class HoldCircuit(md.NoisyCircuit):
    """memory_density's circuit with hold points: points [n_in, n_in+n_inner) are ordinary inner points, the next
    n_hold are hold points; both count as the circuit's n_hid points."""

    def __init__(self, n_in, n_inner, n_hold, n_out, seed, dev, noise=0.0):
        assert 0 < n_hold <= n_inner
        super().__init__(n_in, n_inner + n_hold, n_out, seed, dev, noise)
        self.n_inner, self.n_hold = n_inner, n_hold
        N = self.N
        q0, q1 = n_in + n_inner, n_in + n_inner + n_hold            # the hold points' rows
        mask = self.gc.mask_up.clone()
        mask[q0:q1, :] = 0.0
        mask[q0:q1, 0:q0] = 1.0                                     # input wires and inner points, rising gates
        mask[q0:q1, N:N + q0] = 1.0                                 # ... and their falling gates
        self.gc.mask_up = mask
        self.gc.mask_dn = mask.clone()
        shift = md._row_mean(2 * q0) - md._row_mean(2 * q1)         # starting weights follow the smaller fan-in
        with torch.no_grad():
            self.gc.w_up[q0:q1, n_in:] += shift
            self.gc.w_dn[q0:q1, n_in:] += shift
            u = math.log(HOLD_C / 0.002) / self._log_span            # the bench's capacitance scale (0.002 to 2.0)
            self.gc.c[q0:q1] = math.log(u / (1.0 - u))
        g = torch.Generator(device=dev).manual_seed(7000 + seed)
        thr = 0.3 + 0.4 * torch.rand(n_hold, generator=g, device=dev)
        self.sw_a = nn.Parameter(torch.full((n_hold,), 8.0, device=dev))   # opens as its inner point rises past thr
        self.sw_b = nn.Parameter(-8.0 * thr)
        self.links = int(2 * mask.sum().item() + 2 * N + 2 * n_hold)
        self.trace = None              # a list to record the switches' openness in (diagnostics only)
        self.bench_leak = False        # self-test only: keep the bench's learned leak on the hold points

    def groups(self):
        g = super().groups()
        g[1] = dict(g[1], params=list(g[1]["params"]) + [self.sw_a, self.sw_b])   # with the gates and capacitors
        return g

    def prepare(self):
        super().prepare()
        p, nc, nh = self._sp, self.n_in + self.n_hid, self.n_hold
        if not self.bench_leak:
            g0c = p["g0c"]
            leak = torch.full((nh,), HOLD_LEAK, dtype=g0c.dtype, device=g0c.device)
            p["g0c"] = torch.cat([g0c[:nc - nh], leak, g0c[nc:2 * nc - nh], leak])
        p["sa"], p["sb"] = self.sw_a, self.sw_b
        p["ctrl"] = torch.arange(self.n_in, self.n_in + nh, device=p["g0c"].device)
        p["plain"] = nc - nh

    def _cpass(self, vg, v, I, k, record=False):
        """one_pass_fast for the input wires, inner and hold points, the hold rows' links scaled by their switches."""
        p = self._sp
        s = torch.sigmoid(torch.addcmul(p["b"], p["a"], vg.repeat(1, 2)))
        R = s @ p["Wc"].T
        sw = torch.sigmoid(torch.addcmul(p["sb"], p["sa"], vg[:, p["ctrl"]]))
        if record and self.trace is not None:
            self.trace.append(sw.detach().mean(0))
        m = torch.cat([torch.ones(sw.shape[0], p["plain"], device=sw.device, dtype=sw.dtype), sw], 1).repeat(1, 2)
        G = R * m + p["g0c"]
        n = G.shape[1] // 2
        up = G[:, :n]
        total = (up + G[:, n:]).clamp_min(_TINY)
        return torch.addcmul(v, torch.expm1(total * k), (up + I) / total - v, value=-1.0)

    def _step(self, vc, vo, Ic, dt):
        p = self._sp
        vc_mid = self._cpass(vc, vc, Ic, p["kc"] * (0.5 * dt))
        vc_new = self._cpass(vc_mid, vc, Ic, p["kc"] * dt, record=True)
        vo_new = self._pass(p["a"], p["b"], p["Wo"], p["g0o"], vc_mid, vo, 0.0, p["ko"] * dt)
        return vc_new, vo_new

    @torch.no_grad()
    def rest_state(self, B, dt=0.01, n_steps=30):
        """The bench's resting start (30 steps of 10 ms from 0.5 V, no input), stepped with the switches."""
        self.prepare()
        h1 = self.n_in + self.n_hid
        v = torch.full((B, self.N), 0.5, device=self.gc.c.device, dtype=torch.float32)
        vc, vo = v[:, :h1], v[:, h1:]
        Ic = torch.zeros_like(vc)
        keep, self.trace = self.trace, None
        for _ in range(n_steps):
            vc, vo = self._step(vc, vo, Ic, dt)
        self.trace = keep
        return torch.cat([vc, vo], 1)


# ------------------------------------------------------------------------------------ diagnostics
@torch.no_grad()
def switch_trace(task, net, gap, n=256, n_sub=4):
    """How open the switches are, beat by beat (mean over strings), during the string, the gap and the read-back."""
    s, x = task.batch(n, torch.Generator(device=task.dev).manual_seed(555), gap)
    net.trace = []
    try:
        task.roll(net, x, n_sub)
        tr = torch.stack(net.trace)
    finally:
        net.trace = None
    per_beat = tr.view(x.shape[1], n_sub, -1).mean(1)             # (beats, hold points)
    L = task.L
    parts = dict(string=per_beat[:L], gap=per_beat[L:L + gap], read=per_beat[L + gap:])
    out = dict(gap_beats=gap, mean_by_beat=[round(float(v), 4) for v in per_beat.mean(1)])
    for k, v in parts.items():
        out[f"{k}_mean"] = round(float(v.mean()), 4)
        out[f"{k}_by_point"] = [round(float(a), 3) for a in v.mean(0)]
    return out


# ------------------------------------------------------------------------------------ building and running
def build(kind, L, noise, seed, dev):
    torch.manual_seed(seed)
    task = md.StoreTask(dev, L)
    if kind == "hold":
        return task, HoldCircuit(task.n_in, INNER, HOLD, task.n_out, seed, dev, noise)
    return task, md.NoisyCircuit(task.n_in, INNER + HOLD, task.n_out, seed, dev, noise)


def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cpu"
    task = md.StoreTask(dev, 5)
    net = HoldCircuit(task.n_in, 8, 6, task.n_out, 1, dev)
    N, n_in = net.N, task.n_in
    q0, q1 = n_in + 8, n_in + 14
    m = net.gc.mask_up
    want_hold = torch.zeros(6, 2 * N)
    want_hold[:, :q0] = 1.0
    want_hold[:, N:N + q0] = 1.0
    check("hold points hear the input wires and the inner points only", torch.equal(m[q0:q1], want_hold)
          and torch.equal(net.gc.mask_dn, m))
    want_inner = torch.zeros(8, 2 * N)
    want_inner[:, :q1] = 1.0
    want_inner[:, N:N + q1] = 1.0
    check("inner points hear the input wires, the inner points and the hold points", torch.equal(m[n_in:q0], want_inner))
    want_out = torch.zeros(N - q1, 2 * N)
    want_out[:, n_in:q1] = 1.0
    want_out[:, N + n_in:N + q1] = 1.0
    check("readout points hear the inner and hold points only", torch.equal(m[q1:], want_out))
    gp = net.groups()
    check("the switches learn with the gates and capacitors", any(p is net.sw_a for p in gp[1]["params"])
          and any(p is net.sw_b for p in gp[1]["params"]) and len(gp) == 3)

    # 1. with every switch held on and the bench's own leak, the hold circuit is the bench circuit (values, gradients)
    for L, sub in ((5, 2), (5, 4), (12, 4)):
        t = md.StoreTask(dev, L)
        net = HoldCircuit(t.n_in, 8, 6, t.n_out, 3, dev)
        net.bench_leak = True
        with torch.no_grad():
            net.sw_a.zero_()
            net.sw_b.fill_(40.0)
        net.refresh_rest()
        s, x = t.batch(32, torch.Generator().manual_seed(4))
        res = []
        for split in (True, False):
            net.split = split
            net.zero_grad(set_to_none=True)
            loss = F.cross_entropy(t.roll(net, x, sub).reshape(-1, md.K), s.reshape(-1))
            loss.backward()
            res.append((loss.detach(), [p.grad.clone() for n_, p in net.named_parameters() if not n_.startswith("sw_")]))
        dl = abs(float(res[0][0] - res[1][0]))
        dg = max(float((a - b).abs().max() / (b.abs().max() + 1e-12)) for a, b in zip(res[0][1], res[1][1]))
        check(f"switches on + bench leak = the bench's step (load {L}, {sub} steps a beat)", dl < 1e-5 and dg < 1e-3,
              f"(loss differs by {dl:.1e}, gradients by {dg:.1e})")

    # 2. a shut switch keeps the level through 1 s of busy inner points; an open one does not
    t = md.StoreTask(dev, 5)
    for state, b in (("shut", -40.0), ("open", 40.0)):
        net = HoldCircuit(t.n_in, 8, 6, t.n_out, 2, dev)
        with torch.no_grad():
            net.sw_a.zero_()
            net.sw_b.fill_(b)
            net.refresh_rest()
            net.prepare()
            v = net.rest.expand(64, -1).clone()
            v[:, q0:q1] = 0.9
            gen = torch.Generator().manual_seed(9)
            for _ in range(50):
                x = F.one_hot(torch.randint(md.K + 1, (64,), generator=gen), md.K + 1).float()
                v = net.beat(v, x, 4)
            C = net.P.C[q0:q1]
            want = 0.5 + 0.4 * torch.exp(-1.0 / (C / (2 * HOLD_LEAK)))
            moved = float((v[:, q0:q1] - want).abs().max())
        if state == "shut":
            check("a shut switch: the hold point keeps 0.9 V over 1 s, drifting only by its own leak", moved < 1e-3,
                  f"(off the leak's curve by {moved:.1e}; kept {float(v[:, q0:q1].mean()):.4f})")
        else:
            check("an open switch: the hold point follows the inner points", moved > 0.05, f"(moved {moved:.2f} V)")

    # 3. noise reaches the hold points as it reaches the inner points
    net = HoldCircuit(t.n_in, 8, 6, t.n_out, 1, dev, noise=0.01)
    net.prepare()
    net._step = lambda vc, vo, Ic, dt: (vc, vo)
    with torch.no_grad():
        v = torch.full((4096, net.N), 0.5)
        d = net.beat(v, torch.zeros(4096, net.n_in), 4) - v
    sd_hold = float(d[:, q0:q1].std())
    check("noise 0.01 V per beat on the hold points", abs(sd_hold - 0.01) < 0.0003 and float(d[:, :n_in].abs().max()) == 0,
          f"(spread {sd_hold:.5f})")

    # 4. a few updates of each, at small size, with the switch record
    for kind in ("hold", "plain"):
        for noise in (0.0, 0.01):
            tk, net = build(kind, 4, noise, 1, dev)
            curve, _ = md.train("circuit", tk, net, 1, 6, net.n_hid, 16, 3, dev, lambda msg: None)
            fin = tk.final_eval(net, n=64)
            extra = ""
            if kind == "hold":
                sw = switch_trace(tk, net, md.GAP, n=32)
                extra = f", switches {sw['string_mean']:.2f} / {sw['gap_mean']:.2f} / {sw['read_mean']:.2f}"
                good = len(sw["mean_by_beat"]) == 4 + md.GAP + md.READ
            else:
                good = True
            check(f"{kind}, noise {noise}: trains and tests", np.isfinite(curve[-1]["loss"]) and "bits_held" in fin["test"]
                  and good, f"(loss {curve[-1]['loss']}{extra})")
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def timing():
    dev = "cpu"
    print("seconds per update at 1 thread, 64 strings (projected minutes for 4,000 updates)")
    for kind, L in (("hold", 24), ("hold", 16), ("hold", 4), ("plain", 16), ("plain", 4)):
        task, net = build(kind, L, 0.01, 1, dev)
        net.refresh_rest()
        opt = torch.optim.Adam([dict(g) for g in net.groups()])
        gen = torch.Generator().manual_seed(0)
        secs = []
        for u in range(6):
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = task.train_loss(net, 64, gen, lb.substeps(net, task, u % 2))
            loss.backward()
            opt.step()
            secs.append(time.perf_counter() - t0)
        s = float(np.mean(secs[2:]))
        print(f"  {kind:6s} load {L:3d}: {s:6.3f} s/update  ~{s * 4000 * 1.15 / 60:6.1f} min", flush=True)
    return 0


def digest(folder):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json"))]
    if not rows:
        print("no results")
        return 0
    rows.sort(key=lambda r: (r["network"], r["noise"], r["seed"], r["task"]["load"]))
    head = (f"{'name':<26}{'net':<7}{'noise':>6}{'seed':>5}{'load':>5}{'offer':>6}{'held':>7}{'symb%':>7}{'b/pt':>6}"
            f"{'prob':>7}{'8st':>7}{'1s gap':>7}{'sw str':>7}{'sw gap':>7}{'min':>6}")
    print(head)
    print("-" * len(head))
    for r in rows:
        f = r["final"]
        t = f["test"]
        sw = r.get("switches", {}).get("trained_gap", {})
        swa = f"{sw['string_mean']:.2f}" if sw else "-"
        swg = f"{sw['gap_mean']:.2f}" if sw else "-"
        print(f"{r['name']:<26}{r['network']:<7}{r['noise']:>6}{r['seed']:>5}{r['task']['load']:>5}"
              f"{t['bits_offered']:>6.0f}{t['bits_held']:>7.1f}{t['symbols_right_pct']:>7.1f}{t['bits_per_inner_point']:>6.2f}"
              f"{t['bits_from_probabilities']:>7.1f}{f['at_8_steps_per_beat']['bits_held']:>7.1f}"
              f"{f['gap_1s']['bits_held']:>7.1f}{swa:>7}{swg:>7}{r['seconds'] / 60:>6.1f}")
    cap = {}
    for r in rows:
        key = (r["network"], r["noise"], r["seed"])
        b = r["final"]["test"]["bits_held"]
        if b > cap.get(key, (-1, None, None))[0]:
            cap[key] = (b, r["task"]["load"], r)
    plain16 = {}
    for p in sorted(PLAIN16.glob("circuit_L*_noise0_s*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        b = r["final"]["test"]["bits_held"]
        plain16[r["seed"]] = max(plain16.get(r["seed"], -1), b)
    print("\ncapacity (most bits held at any load; load in brackets)")
    S = (1, 2, 3)
    for net in ("hold", "plain"):
        for noise in sorted({k[1] for k in cap if k[0] == net}):
            txt = "  ".join(f"s{s}: {cap[(net, noise, s)][0]:6.1f} (L{cap[(net, noise, s)][1]})"
                            if (net, noise, s) in cap else f"s{s}:      -" for s in S)
            print(f"  {net:6s} noise {noise:<5}  {txt}")
    print(f"  plain 16 points (memory_density), noise 0: {[plain16.get(s) for s in S]}")

    def c(net, noise):
        return [cap[(net, noise, s)][0] if (net, noise, s) in cap else None for s in S]

    have = lambda vals: all(v is not None for v in vals)  # noqa: E731
    h0, h1, p0 = c("hold", 0.0), c("hold", 0.01), c("plain", 0.0)
    p16 = [plain16.get(s) for s in S]

    def verdict(vals, test):
        return ("PASS" if test() else "FAIL") if have(vals) else "incomplete"

    print("\nmarks (seeds 1, 2, 3)")
    print(f"  validity, plain 32 holds at least plain 16 less 1 bit: {p0} vs {p16} -> "
          f"{verdict(p0 + p16, lambda: all(a >= b - 1.0 for a, b in zip(p0, p16)))}")
    print(f"  H1, hold beats plain 32, no noise: {h0} vs {p0} -> {verdict(h0 + p0, lambda: all(a > b for a, b in zip(h0, p0)))}")
    print(f"  H2, hold holds more than 16 bits: {h0} -> {verdict(h0, lambda: all(v > 16 for v in h0))}")
    print(f"  H3, hold holds more than 32 bits: {h0} -> {verdict(h0, lambda: all(v > 32 for v in h0))}")
    if have(h0):
        best = [cap[("hold", 0.0, s)][2] for s in S]
        g1 = [r["final"]["gap_1s"]["bits_held"] for r in best]
        print(f"  H4, at its best load hold keeps half its bits over a 1 s gap: {g1} of {h0} -> "
              f"{'PASS' if all(a >= 0.5 * b for a, b in zip(g1, h0)) else 'FAIL'}")
        sw = [r.get("switches", {}).get("trained_gap", {}) for r in best]
        if all(sw):
            shut = [x["gap_mean"] < 0.5 * x["string_mean"] for x in sw]
            print(f"  reported, switches shut for the gap (gap openness under half the string's), best load: "
                  f"{[(x['string_mean'], x['gap_mean']) for x in sw]} -> {shut}")
    print(f"  H5, hold keeps half its capacity with 0.01 V noise: {h1} vs {h0} -> "
          f"{verdict(h0 + h1, lambda: all(b >= 0.5 * a for a, b in zip(h0, h1)))}")
    l16 = {r["seed"]: r["final"]["test"]["bits_held"] for r in rows if r["network"] == "hold" and r["noise"] == 0.0
           and r["task"]["load"] == 16}
    l24 = {r["seed"]: r["final"]["test"]["bits_held"] for r in rows if r["network"] == "hold" and r["noise"] == 0.0
           and r["task"]["load"] == 24}
    if l16 and l24:
        print(f"  reported, load 24 holds more than load 16 (a hold point carrying more than one symbol): "
              f"{[(l16.get(s), l24.get(s)) for s in S]}")
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("selftest", "timing"):
        torch.set_num_threads(1)
        sys.exit(selftest() if sys.argv[1] == "selftest" else timing())
    if len(sys.argv) > 1 and sys.argv[1] == "digest":
        sys.exit(digest(sys.argv[2] if len(sys.argv) > 2 else OUT))
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("hold", "plain"))
    ap.add_argument("--load", type=int, required=True)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", default=str(OUT))
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    dev = "cpu"
    name = o.name or f"{o.kind}_L{o.load}_noise{o.noise:g}_s{o.seed}"
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def say(msg):
        print(msg, flush=True)

    task, net = build(o.kind, o.load, o.noise, o.seed, dev)
    say(f"[{name}] {task.describe()}, noise {o.noise} V per beat, {net.n_hid} points, size {net.size():,}, "
        f"{o.updates} updates, {o.batch} strings, {o.threads} threads")
    curve, secs = md.train("circuit", task, net, o.seed, o.updates, net.n_hid, o.batch, 100, dev, say)
    t0 = time.perf_counter()
    final = task.final_eval(net)
    res = dict(name=name, network=o.kind, seed=o.seed, noise=o.noise, updates=o.updates, batch=o.batch,
               points=net.n_hid, threads=o.threads, size=net.size(), seconds=round(secs, 1), task=task.describe(),
               curve=curve, final=final)
    if o.kind == "hold":
        res["switches"] = dict(trained_gap=switch_trace(task, net, md.GAP), gap_1s=switch_trace(task, net, md.GAP_LONG),
                               a=[round(float(v), 3) for v in net.sw_a.detach()],
                               threshold=[round(float(-b / a), 3) if abs(float(a)) > 1e-6 else None
                                          for a, b in zip(net.sw_a.detach(), net.sw_b.detach())])
    res["final_test_seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / f"{name}.json").write_text(json.dumps(res), encoding="utf-8")
    t = final["test"]
    say(f"  => [{name}] {secs:.0f}s: {t['bits_held']} of {t['bits_offered']:.0f} bits held "
        f"({t['bits_per_inner_point']} per point), symbols {t['symbols_right_pct']}%, 1 s gap {final['gap_1s']['bits_held']}")
    say("exit=0")


if __name__ == "__main__":
    main()
