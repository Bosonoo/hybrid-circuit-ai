"""Store and read back: how many bits the circuit holds per inner point (10 December 2026).
Marks and predictions, written before this script: pass_marks_memory_density.txt.

A string of L symbols (each one of 16, so 4 bits) arrives one symbol per beat on 16 lanes; then 10 quiet beats
(0.2 s); then a read-back lane comes on for 3 beats, and at the end of the third the network names every symbol at
once: L groups of 16 readout points, the highest in each group is its answer. The readout points hear only the inner
points (not the input lanes, not each other), so whatever crosses the gap is held by the inner points. Optional noise,
in volts per beat, on every inner and readout point, in practice and in test.

usage:
  python -I -B -u memory_density.py <circuit|gru> --load 8 [--noise 0.01] [--seed 1] [--updates 3000] [--hid 16]
                  [--batch 64] [--threads 2] [--name x] [--out folder]
  python -I -B -u memory_density.py selftest
  python -I -B -u memory_density.py timing [--updates 3000]
  python -I -B    memory_density.py digest [folder]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402
import recipe as rc  # noqa: E402
from exp.exp6_circuit_native_architectures import _TINY  # noqa: E402  (lane_bench put the project on the path)

K = 16                  # symbols
GAP = 10                # quiet beats between the string and the read-back
READ = 3                # beats of the read-back lane; scored at the end of the last
GAP_LONG = 50           # the stretched gap for the extra test (1 s)
LOADS = (2, 4, 8, 12, 16)
OUT = HERE / "results" / "memory_density"


# ------------------------------------------------------------------------------------ the networks
def _row_mean(fan_in):
    p = min(max(1.0 / (0.3 * max(fan_in, 1)), 1e-5), 0.5)         # the bench's starting rule (exp6 cmos_multigate)
    return math.log(p / (1.0 - p))


class NoisyCircuit(lb.CircuitNet):
    """The bench's circuit, with the readout points hearing only the inner points, and optional noise."""

    def __init__(self, n_in, n_hid, n_out, seed, dev, noise=0.0):
        super().__init__(n_in, n_hid, n_out, seed, dev, lit=1.0)
        N, h0, h1 = self.N, n_in, n_in + n_hid
        mask = self.gc.mask_up.clone()
        mask[h1:, :] = 0.0
        mask[h1:, h0:h1] = 1.0                                      # rising gates of the inner points
        mask[h1:, N + h0:N + h1] = 1.0                              # falling gates of the inner points
        self.gc.mask_up = mask
        self.gc.mask_dn = mask.clone()
        shift = _row_mean(2 * n_hid) - _row_mean(2 * N)             # the starting weights follow the smaller fan-in
        with torch.no_grad():
            self.gc.w_up[h1:] += shift
            self.gc.w_dn[h1:] += shift
        self.links = int(2 * mask.sum().item() + 2 * N)
        self.noise = float(noise)
        self.noise_gen = torch.Generator(device=dev).manual_seed(5000 + seed)
        self.split = True          # step the readout block on its own (exact; see _step); False = the bench's step
        h = torch.arange(h1, device=dev)
        o = torch.arange(h1, N, device=dev)
        self._core = torch.cat([h, N + h])                           # rows/columns of the input wires and inner points
        self._outi = torch.cat([o, N + o])                           # rows of the readout points

    def prepare(self):
        super().prepare()
        P, h1 = self.P, self.n_in + self.n_hid
        self._sp = dict(Wc=P.W[self._core][:, self._core], Wo=P.W[self._outi][:, self._core],
                        a=P.a[self._core], b=P.b[self._core], g0c=P.g0[self._core], g0o=P.g0[self._outi],
                        kc=P.neg_inv_C[:h1], ko=P.neg_inv_C[h1:])

    @staticmethod
    def _pass(a, b, W, g0, vg, v, I, k):
        """exp6's one_pass_fast, restricted to some target points; vg = the gate sources' voltages."""
        s = torch.sigmoid(torch.addcmul(b, a, vg.repeat(1, 2)))
        G = s @ W.T + g0
        n = G.shape[1] // 2
        up = G[:, :n]
        total = (up + G[:, n:]).clamp_min(_TINY)
        return torch.addcmul(v, torch.expm1(total * k), (up + I) / total - v, value=-1.0)

    def _step(self, vc, vo, Ic, dt):
        """exp6's step_exact, split in two. Nothing hears the readout points, and they hear only the inner points, so
        the input wires and inner points step as a circuit of their own, and the readout points follow from the inner
        points' midpoint voltages, as in the second pass of step_exact. The same sums, without the zero links."""
        p = self._sp
        vc_mid = self._pass(p["a"], p["b"], p["Wc"], p["g0c"], vc, vc, Ic, p["kc"] * (0.5 * dt))
        vc_new = self._pass(p["a"], p["b"], p["Wc"], p["g0c"], vc_mid, vc, Ic, p["kc"] * dt)
        vo_new = self._pass(p["a"], p["b"], p["Wo"], p["g0o"], vc_mid, vo, 0.0, p["ko"] * dt)
        return vc_new, vo_new

    def beat(self, v, x, n_sub):
        assert x.dim() == 2
        if not self.split and self.noise <= 0.0:
            return super().beat(v, x, n_sub)
        dt = lb.BEAT_S / n_sub
        sd = self.noise / math.sqrt(n_sub)                          # the same spread per beat at any step count
        n_in, h1 = self.n_in, self.n_in + self.n_hid
        if self.split:
            Ic = F.pad(self.k * x, (0, h1 - n_in))
            vc, vo = v[:, :h1], v[:, h1:]
            for _ in range(n_sub):
                vc, vo = self._step(vc, vo, Ic, dt)
                if self.noise > 0.0:
                    z = torch.randn(v.shape[0], self.N - n_in, generator=self.noise_gen, device=v.device) * sd
                    vc = torch.cat([vc[:, :n_in], (vc[:, n_in:] + z[:, :self.n_hid]).clamp(0.0, 1.0)], 1)
                    vo = (vo + z[:, self.n_hid:]).clamp(0.0, 1.0)
            return torch.cat([vc, vo], 1)
        I = F.pad(self.k * x, (0, self.N - n_in))
        for _ in range(n_sub):
            v = self.step_exact(self.P, v, I, dt)
            z = torch.randn(v.shape[0], self.N - n_in, generator=self.noise_gen, device=v.device) * sd
            v = torch.cat([v[:, :n_in], (v[:, n_in:] + z).clamp(0.0, 1.0)], 1)
        return v


class NoisyGRU(lb.GRUNet):
    """The bench's GRU; noise of the same share of its range (its state runs from -1 to 1)."""

    def __init__(self, n_in, n_hid, n_out, seed, dev, noise=0.0):
        super().__init__(n_in, n_hid, n_out, seed, dev)
        self.noise = float(noise)
        self.noise_gen = torch.Generator(device=dev).manual_seed(5000 + seed)

    def beat(self, h, x, n_sub):
        h = super().beat(h, x, n_sub)
        if self.noise > 0.0:
            z = torch.randn(h.shape, generator=self.noise_gen, device=h.device) * (2.0 * self.noise)
            h = (h + z).clamp(-1.0, 1.0)
        return h


# ------------------------------------------------------------------------------------ the task
def fano_bits(p, k=K):
    """The least information (bits) that a share p of right answers over k equally likely choices can carry."""
    p = float(p)
    if p <= 1.0 / k:
        return 0.0
    e = 1.0 - p
    h = 0.0 if e <= 0.0 else -(e * math.log2(e) + p * math.log2(p))
    return max(0.0, math.log2(k) - h - e * math.log2(k - 1))


class StoreTask:
    S = 1

    def __init__(self, dev, L, gap=GAP, read=READ):
        self.dev, self.L, self.gap, self.read = dev, L, gap, read
        self.n_in = K + 1                                           # 16 symbol lanes + the read-back lane
        self.n_out = L * K
        self.lit = 1.0
        self.mark_len = L

    def describe(self):
        return dict(load=self.L, symbols=K, bits_offered=self.L * math.log2(K), gap_beats=self.gap,
                    read_beats=self.read, lanes_in=self.n_in, readout_points=self.n_out)

    def batch(self, B, gen, gap=None):
        gap = self.gap if gap is None else gap
        s = torch.randint(K, (B, self.L), generator=gen, device=self.dev)
        x = torch.zeros(B, self.L + gap + self.read, self.n_in, device=self.dev)
        x[:, :self.L, :K] = F.one_hot(s, K).float()
        x[:, self.L + gap:, K] = 1.0
        return s, x

    def roll(self, net, x, n_sub):
        """Logits (B, L, K) at the end of the last read-back beat."""
        net.prepare()
        st = net.start(x.shape[0])
        for t in range(x.shape[1]):
            st = net.beat(st, x[:, t], n_sub)
        return net.to_logits(net.out(st)).view(-1, self.L, K)

    def train_loss(self, net, B, gen, n_sub):
        s, x = self.batch(B, gen)
        return F.cross_entropy(self.roll(net, x, n_sub).reshape(-1, K), s.reshape(-1))

    @torch.no_grad()
    def test(self, net, n=2048, n_sub=None, gap=None, chunk=512):
        gen = torch.Generator(device=self.dev).manual_seed(777_000 + self.L)   # the same strings for every network
        keep = getattr(net, "noise_gen", None)
        if keep is not None:                                        # test noise of its own; practice noise untouched
            net.noise_gen = torch.Generator(device=self.dev).manual_seed(999_000 + self.L)
        try:
            n_sub = lb.substeps(net, self) if n_sub is None else n_sub
            right = torch.zeros(self.L, dtype=torch.float64)
            whole, ce = 0, 0.0
            for i in range(0, n, chunk):
                s, x = self.batch(min(chunk, n - i), gen, gap)
                lg = self.roll(net, x, n_sub)
                hit = lg.argmax(-1) == s
                right += hit.double().sum(0).cpu()
                whole += int(hit.all(1).sum())
                ce += float(F.cross_entropy(lg.reshape(-1, K).double(), s.reshape(-1), reduction="sum"))
        finally:
            if keep is not None:
                net.noise_gen = keep
        acc = (right / n).tolist()
        bits = sum(fano_bits(p) for p in acc)
        offered = self.L * math.log2(K)
        return dict(bits_held=round(bits, 3), bits_offered=offered,
                    bits_per_inner_point=round(bits / net.n_hid, 4),
                    bits_from_probabilities=round(max(0.0, offered - ce / n / math.log(2.0)), 3),
                    symbols_right_pct=round(100.0 * float(np.mean(acc)), 2),
                    words_right_pct=round(100.0 * whole / n, 2),
                    by_position_pct=[round(100.0 * p, 1) for p in acc], n=n)

    def quick_eval(self, net, n=256):
        r = self.test(net, n=n)
        return dict(words_right_pct=r["words_right_pct"], symbols_right_pct=r["symbols_right_pct"],
                    bits_held=r["bits_held"])

    def final_eval(self, net, n=2048):
        out = dict(test=self.test(net, n=n), gap_1s=self.test(net, n=n, gap=GAP_LONG))
        if net.kind == "circuit":
            out["at_8_steps_per_beat"] = self.test(net, n=n, n_sub=8)
        return out


# ------------------------------------------------------------------------------------ building and running
def build(kind, L, noise, seed, hid, dev):
    torch.manual_seed(seed)
    task = StoreTask(dev, L)
    cls = NoisyCircuit if kind == "circuit" else NoisyGRU
    return task, cls(task.n_in, hid, task.n_out, seed, dev, noise)


def train(kind, task, net, seed, updates, hid, batch, eval_every, dev, say):
    if kind == "gru":
        return lb.train(net, task, updates, batch, seed, say, eval_every=eval_every)
    a = rc.options().parse_args(["memory_density", "--seed", str(seed), "--updates", str(updates), "--hid", str(hid),
                                 "--batch", str(batch), "--eval-every", str(eval_every), "--device", dev,
                                 "--rest-every", "0"])
    curve, secs, _, _, _ = rc.train(net, task, a, say)
    return curve, secs


class _Fake:
    """Hand-made memories for the self-test: perfect (keeps every symbol) or none (keeps nothing)."""

    kind = "gru"

    def __init__(self, L, keep, hid=16):
        self.L, self.keep, self.n_hid = L, keep, hid

    def prepare(self):
        pass

    def start(self, B):
        return torch.zeros(B, self.L * K + 1)

    def beat(self, st, x, n_sub):
        st = st.clone()
        t = int(st[0, -1])
        if self.keep and t < self.L:
            st[:, t * K:(t + 1) * K] = x[:, :K]
        st[:, -1] += 1
        return st

    def out(self, st):
        return st[:, :-1]

    def to_logits(self, raw):
        return 10.0 * raw


def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cpu"
    # 1. the lanes
    task = StoreTask(dev, 5)
    s, x = task.batch(32, torch.Generator().manual_seed(1))
    check("the string arrives one symbol per beat, one lane at a time",
          torch.equal(x[:, :5, :K].argmax(-1), s) and bool((x[:, :5, :K].sum(-1) == 1).all()))
    check("then 10 quiet beats, then the read-back lane alone for 3 beats",
          bool((x[:, 5:15] == 0).all()) and bool((x[:, 15:, K] == 1).all()) and bool((x[:, 15:, :K] == 0).all())
          and x.shape[1] == 18 and bool((x[:, :15, K] == 0).all()))

    # 2. the readout points hear only the inner points
    net = NoisyCircuit(task.n_in, 8, task.n_out, 1, dev)
    m, N, h0, h1 = net.gc.mask_up, net.N, task.n_in, task.n_in + 8
    want = torch.zeros(N - h1, 2 * N)
    want[:, h0:h1] = 1.0
    want[:, N + h0:N + h1] = 1.0
    ref = lb.CircuitNet(task.n_in, 8, task.n_out, 1, dev)
    check("readout points hear the inner points' gates and nothing else", torch.equal(m[h1:], want)
          and torch.equal(net.gc.mask_dn, m))
    check("inner points are wired as on the bench", torch.equal(m[:h1], ref.gc.mask_up[:h1])
          and torch.equal(net.gc.w_up[:h1], ref.gc.w_up[:h1]))
    empty = NoisyCircuit(task.n_in, 0, task.n_out, 1, dev)          # no inner points: nothing can carry the string
    empty.refresh_rest()
    s, x = task.batch(64, torch.Generator().manual_seed(2))
    with torch.no_grad():
        lg = task.roll(empty, x, 4)
    check("with no inner points the read-back is the same for every string", float((lg - lg[:1]).abs().max()) == 0.0)

    # 3. the split step is the bench's step (the same sums without the zero links), values and gradients
    for L, sub in ((5, 2), (5, 4), (16, 4)):
        t = StoreTask(dev, L)
        net = NoisyCircuit(t.n_in, 16, t.n_out, 3, dev)
        net.refresh_rest()
        s, x = t.batch(32, torch.Generator().manual_seed(4))
        res = []
        for split in (True, False):
            net.split = split
            net.zero_grad(set_to_none=True)
            loss = F.cross_entropy(t.roll(net, x, sub).reshape(-1, K), s.reshape(-1))
            loss.backward()
            res.append((loss.detach(), [p.grad.clone() for p in net.parameters()]))
        dl = abs(float(res[0][0] - res[1][0]))
        dg = max(float((a - b).abs().max() / (b.abs().max() + 1e-12)) for a, b in zip(res[0][1], res[1][1]))
        check(f"split step = the bench's step (load {L}, {sub} steps per beat)", dl < 1e-5 and dg < 1e-3,
              f"(loss differs by {dl:.1e}, gradients by {dg:.1e} of their size)")
    # noise, in both forms of the step
    for split in (True, False):
        for sub in (2, 4):
            net = NoisyCircuit(task.n_in, 8, task.n_out, 1, dev, noise=0.01)
            net.split = split
            net.prepare()
            net.step_exact = lambda P, v, I, dt: v                  # freeze the circuit to see the noise alone
            net._step = lambda vc, vo, Ic, dt: (vc, vo)
            with torch.no_grad():
                v = torch.full((4096, net.N), 0.5)
                d = net.beat(v, torch.zeros(4096, net.n_in), sub) - v
            sd_in, sd_rest = float(d[:, :net.n_in].std()), float(d[:, net.n_in:].std())
            check(f"noise 0.01 V per beat ({'split' if split else 'bench'} step, {sub} steps per beat): inner and "
                  f"readout points only", sd_in == 0.0 and abs(sd_rest - 0.01) < 0.0003, f"(spread {sd_rest:.5f})")
    g = NoisyGRU(task.n_in, 8, task.n_out, 1, dev, noise=0.01)
    h = torch.zeros(4096, 8)
    with torch.no_grad():
        d = g.beat(h, torch.zeros(4096, task.n_in), 1) - lb.GRUNet.beat(g, h, torch.zeros(4096, task.n_in), 1)
    check("GRU noise: 0.02 per beat on its -1 to 1 state", abs(float(d.std()) - 0.02) < 0.0005,
          f"(spread {float(d.std()):.5f})")

    # 4. the score
    check("bits: all right = 4, chance = 0, half right = 1.047",
          fano_bits(1.0) == 4.0 and fano_bits(1 / 16) == 0.0 and abs(fano_bits(0.5) - 1.0466) < 1e-3)
    for L in (2, 16):
        t = StoreTask(dev, L)
        full, none = t.test(_Fake(L, True), n=1024), t.test(_Fake(L, False), n=1024)
        check(f"a perfect memory holds every bit, no memory holds none (load {L})",
              full["bits_held"] == 4 * L and full["words_right_pct"] == 100.0 and none["bits_held"] < 0.05 * L,
              f"({none['bits_held']} bits by luck)")

    # 5. a few updates of each, at small size
    for kind in ("circuit", "gru"):
        for noise in (0.0, 0.01):
            t, net = build(kind, 4, noise, 1, 8, dev)
            curve, _ = train(kind, t, net, 1, 6, 8, 16, 3, dev, lambda msg: None)
            fin = t.final_eval(net, n=64)
            check(f"{kind}, noise {noise}: trains and tests", np.isfinite(curve[-1]["loss"]) and "bits_held" in fin["test"],
                  f"(loss {curve[-1]['loss']})")
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def timing(updates):
    dev, rows = "cpu", []
    print(f"seconds per update at 2 threads, 64 strings, 16 inner points (projected minutes for {updates} updates)")
    for kind in ("circuit", "gru"):
        for L in LOADS:
            task, net = build(kind, L, 0.01, 1, 16, dev)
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
            t0 = time.perf_counter()
            task.final_eval(net)
            fin = time.perf_counter() - t0
            evals = updates // 100 * 2 * s * 256 / 64 / 2          # quick checks: 256 strings, no gradient (rough)
            rows.append((kind, L, s, (s * updates + evals + fin) / 60.0))
            print(f"  {kind:8s} load {L:3d}: {s:6.3f} s/update  final test {fin:5.1f} s  ~{rows[-1][3]:6.1f} min", flush=True)
    return 0


def digest(folder):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json"))]
    if not rows:
        print("no results")
        return 0
    rows.sort(key=lambda r: (r["network"], r["noise"], r["seed"], r["task"]["load"]))
    head = (f"{'name':<30}{'net':<8}{'noise':>6}{'seed':>5}{'load':>5}{'offer':>6}{'held':>7}{'symb%':>7}{'b/pt':>6}"
            f"{'prob':>7}{'8st':>7}{'1s gap':>7}{'min':>6}")
    print(head)
    print("-" * len(head))
    for r in rows:
        f = r["final"]
        t = f["test"]
        e8 = f.get("at_8_steps_per_beat", {}).get("bits_held", "-")
        print(f"{r['name']:<30}{r['network']:<8}{r['noise']:>6}{r['seed']:>5}{r['task']['load']:>5}"
              f"{t['bits_offered']:>6.0f}{t['bits_held']:>7.1f}{t['symbols_right_pct']:>7.1f}{t['bits_per_inner_point']:>6.2f}"
              f"{t['bits_from_probabilities']:>7.1f}{e8 if e8 == '-' else round(e8, 1):>7}{f['gap_1s']['bits_held']:>7.1f}"
              f"{r['seconds'] / 60:>6.1f}")
    cap = {}
    for r in rows:
        key = (r["network"], r["noise"], r["seed"])
        b = r["final"]["test"]["bits_held"]
        if b > cap.get(key, (-1, None))[0]:
            cap[key] = (b, r["task"]["load"])
    print("\ncapacity (most bits held at any load; load in brackets)")
    seeds = sorted({k[2] for k in cap})
    for net in ("circuit", "gru"):
        for noise in sorted({k[1] for k in cap}):
            vals = [cap.get((net, noise, s)) for s in seeds]
            txt = "  ".join(f"s{s}: {v[0]:6.1f} (L{v[1]})" if v else f"s{s}:      -" for s, v in zip(seeds, vals))
            print(f"  {net:8s} noise {noise:<5}  {txt}")

    def c(net, noise, s):
        v = cap.get((net, noise, s))
        return None if v is None else v[0]

    def l2(net, s):
        for r in rows:
            if r["network"] == net and r["noise"] == 0.0 and r["seed"] == s and r["task"]["load"] == 2:
                return r["final"]["test"]["bits_held"]
        return None

    print("\nmarks (seeds 1, 2, 3)")
    S = (1, 2, 3)
    have = lambda vals: all(v is not None for v in vals)  # noqa: E731
    vv = [l2("gru", s) for s in S]
    print(f"  validity, GRU holds 90% of 8 bits at load 2, no noise: {vv} -> "
          f"{'PASS' if have(vv) and all(v >= 7.2 for v in vv) else ('incomplete' if not have(vv) else 'FAIL')}")
    c0 = [c("circuit", 0.0, s) for s in S]
    c1 = [c("circuit", 0.01, s) for s in S]
    g0 = [c("gru", 0.0, s) for s in S]
    g1 = [c("gru", 0.01, s) for s in S]
    for label, test in (("M1, circuit holds more than 16 bits, no noise", lambda: all(v > 16 for v in c0)),
                        ("M2, circuit holds more than 32 bits, no noise", lambda: all(v > 32 for v in c0))):
        print(f"  {label}: {c0} -> {('PASS' if test() else 'FAIL') if have(c0) else 'incomplete'}")
    if have(c0) and have(c1):
        print(f"  M3, circuit keeps half its capacity with 0.01 V noise: {c1} vs {c0} -> "
              f"{'PASS' if all(b >= 0.5 * a for a, b in zip(c0, c1)) else 'FAIL'}")
    if have(c0) and have(g0):
        print(f"  prediction 4, GRU beats circuit on every seed, no noise: {g0} vs {c0} -> "
              f"{all(g > ci for g, ci in zip(g0, c0))}")
        print(f"  prediction 5, GRU over 2 bits per unit (mean): {np.mean(g0) / 16:.2f} -> {np.mean(g0) / 16 > 2}")
    if have(c0) and have(c1) and have(g0) and have(g1):
        lc, lg = 1 - np.mean(c1) / np.mean(c0), 1 - np.mean(g1) / np.mean(g0)
        print(f"  prediction 6, noise takes a larger share from the circuit: circuit {lc:.0%}, GRU {lg:.0%} -> {lc > lg}")
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        torch.set_num_threads(2)
        sys.exit(selftest())
    if len(sys.argv) > 1 and sys.argv[1] == "timing":
        torch.set_num_threads(2)
        u = int(sys.argv[sys.argv.index("--updates") + 1]) if "--updates" in sys.argv else 3000
        sys.exit(timing(u))
    if len(sys.argv) > 1 and sys.argv[1] == "digest":
        sys.exit(digest(sys.argv[2] if len(sys.argv) > 2 else OUT))
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("circuit", "gru"))
    ap.add_argument("--load", type=int, required=True)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--hid", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", default=str(OUT))
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    name = o.name or f"{o.kind}_L{o.load}_noise{o.noise:g}_s{o.seed}"
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def say(msg):
        print(msg, flush=True)

    task, net = build(o.kind, o.load, o.noise, o.seed, o.hid, o.device)
    say(f"[{name}] {task.describe()}, noise {o.noise} V per beat, size {net.size():,}, {o.updates} updates, "
        f"{o.batch} strings, {o.threads} threads")
    curve, secs = train(o.kind, task, net, o.seed, o.updates, o.hid, o.batch, 100, o.device, say)
    t0 = time.perf_counter()
    final = task.final_eval(net)
    res = dict(name=name, network=o.kind, seed=o.seed, noise=o.noise, updates=o.updates, batch=o.batch,
               inner_points=o.hid, device=o.device, threads=o.threads, size=net.size(), seconds=round(secs, 1),
               final_test_seconds=round(time.perf_counter() - t0, 1), task=task.describe(), curve=curve, final=final)
    (out_dir / f"{name}.json").write_text(json.dumps(res), encoding="utf-8")
    t = final["test"]
    say(f"  => [{name}] {secs:.0f}s: {t['bits_held']} of {t['bits_offered']:.0f} bits held "
        f"({t['bits_per_inner_point']} per inner point), symbols {t['symbols_right_pct']}%")
    say("exit=0")


if __name__ == "__main__":
    main()
