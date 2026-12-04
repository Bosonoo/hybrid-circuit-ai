"""Step 2 of the plan: read a word, wait in silence, then type it (5 December 2026). Marks: pass_marks_step2.txt.

usage:
  python -I -B -u step2.py <version> [--seed 1] [--updates 4000] [--out <folder>]
  python -I -B -u step2.py selftest
  python -I -B -u step2.py bench        (times one practice update at the longest silence, for planning only)

<version>:
  A     the toy circuit as in every test so far (capacitors 3 ms to 1.8 s, none past 2 s)
  B     the same, but the last 64 inner points get large capacitors (2 to 18 s, limit 20 s)
  C     B, and those 64 points are isolated as exp11 isolates its memory part (links into them 1.8 weaker on the
        weight, almost no pull-up or leak), with the circuit's voltages kept as 64-bit numbers
  C32   C with ordinary 32-bit voltages
  gru   the standard network (the ceiling)

lane_bench.py and recipe.py are imported, not changed. The circuits train with recipe.train and the one fixed
start (--rest-every 0); the standard network trains with lane_bench.train.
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
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402
import recipe as rc  # noqa: E402
from model.circuit import K_MAX  # noqa: E402  (lane_bench has put the project folder on the path)

VERSIONS = ("A", "B", "C", "C32", "gru")
N_SLOW = 64
MARK_GAP = 100                                                   # 2 seconds of 20 ms beats
HOLD = (0, 10, 25, 50, 100, 250, 500, 1000, 3000)                # 0, 0.2, 0.5, 1, 2, 5 s practised; 10, 20, 60 s never
SEG = 16                                                         # beats per checkpoint segment in practice


# ------------------------------------------------------------------------------------ the circuit versions
class PauseNet(lb.CircuitNet):
    """The bench's circuit. Version A changes nothing. B gives the last 64 inner points large capacitors.
    C also isolates those 64 points (exp11's values) and keeps the voltages in 64-bit; C32 is C in 32-bit."""

    def __init__(self, n_in, n_hid, n_out, seed, dev, version, lit=1.0):
        super().__init__(n_in, n_hid, n_out, seed, dev, lit=lit)
        assert version in ("A", "B", "C", "C32")
        self.version = version
        h1 = n_in + n_hid
        self.slow = torch.arange(h1 - N_SLOW, h1, device=dev)   # the last 64 inner points
        self.fast = torch.arange(n_in, h1 - N_SLOW, device=dev)  # the other 192
        self.sd = torch.float64 if version == "C" else torch.float32
        with torch.no_grad():
            if version != "A":
                g2 = torch.Generator(device=dev).manual_seed(7000 + seed)
                C_t = torch.exp(math.log(2.0) + torch.rand(N_SLOW, generator=g2, device=dev, dtype=torch.float64)
                                * math.log(18.0 / 2.0))          # 2 s to 18 s, the same draws in B, C and C32
                self.gc.cap_min[self.slow] = 0.02                 # these 64 can move between 0.02 s and 20 s
                u = (torch.log(C_t / 0.02) / self._log_span).clamp(1e-5, 1.0 - 1e-5)
                self.gc.c[self.slow] = torch.log(u / (1.0 - u))
            if version in ("C", "C32"):
                self.gc.w_up[self.slow] -= 1.8                    # exp11: "moderate High-Z isolation (-1.8)"
                self.gc.w_dn[self.slow] -= 1.8
                self.gc.w_bias[self.slow] = -12.0                 # exp11: passive pull-up and leak near zero
                self.gc.w_leak[self.slow] = -12.0

    def prepare(self):
        self.P = self.physical_fast(state_dtype=self.sd)
        self.k = (K_MAX * torch.sigmoid(self.in_gain)).to(self.sd)
        self.bt = self.beta.to(self.sd)

    def start(self, B):
        return self.rest.to(self.sd).expand(B, -1)

    def beat(self, v, x, n_sub):
        return super().beat(v, x.to(self.sd), n_sub)


# ------------------------------------------------------------------------------------ running a sequence
def forward(net, x, n_sub, reset=None):
    """As lane_bench.forward_open: the raw outputs at the end of every beat, (B, T, n_out).
    In practice a long sequence is run in segments under torch.utils.checkpoint, which keeps memory small and gives
    the same gradients. reset = (beat, points): after that beat, those points go back to their starting voltages."""
    net.prepare()
    B, T, S, _ = x.shape
    assert S == 1
    st = net.start(B)
    if torch.is_grad_enabled() and net.kind == "circuit" and T > 2 * SEG:
        assert reset is None

        def run(st, xs):
            outs = []
            for t in range(xs.shape[1]):
                st = net.beat(st, xs[:, t], n_sub)
                outs.append(net.out(st))
            return st, torch.stack(outs, 1)

        parts = []
        for t0 in range(0, T, SEG):
            st, o = checkpoint(run, st, x[:, t0:t0 + SEG, 0], use_reentrant=False)
            parts.append(o)
        return torch.cat(parts, 1)
    outs = []
    for t in range(T):
        st = net.beat(st, x[:, t, 0], n_sub)
        if reset is not None and t == reset[0]:
            st = st.clone()
            st[:, reset[1]] = net.start(B)[:, reset[1]]
        outs.append(net.out(st))
    return torch.stack(outs, 1)


# ------------------------------------------------------------------------------------ the task
class PauseTask(lb.CopyTask):
    """The bench's copy task (8 symbols, words of 1 to 4, one lane per symbol, one output per key) with a silence
    between the word and the 'your turn' cue. With a silence of 0 it is the copy task exactly."""

    def __init__(self, dev, seed=1, updates=4000):
        super().__init__(8, range(1, 5), dev, mark_len=3)
        rng = np.random.default_rng(5000 + seed)                 # the practice silences: one fixed list per seed
        none = rng.random(updates + 1) < 0.2                     # one update in five has no silence
        beats = np.rint(np.exp(rng.uniform(math.log(10.0), math.log(250.0), updates + 1)))    # 0.2 s to 5 s, log scale
        self.gaps = np.where(none, 0, beats).astype(int)
        self.u = 0

    def batch(self, B, gen, lens, held, port_p=1.0, general_on=1.0, gap=0):
        dev = self.dev
        words, lengths = lb.sample_words(B, self.K, lens, gen, dev, held)
        n_max = words.shape[1]
        T = 2 * n_max + gap
        t = torch.arange(T, device=dev)[None, :]
        n = lengths[:, None]
        sym = F.pad(words, (0, T - n_max))
        port_on = (torch.rand(B, generator=gen, device=dev) < port_p).float()    # drawn as CopyTask.batch draws it
        lanes = self.encode(sym, t < n, port_on, general_on)
        turn = (t >= n + gap) & (t < 2 * n + gap)
        x = torch.cat([lanes, turn[:, :, None, None].float().expand(B, T, self.S, 1)], -1)
        tgt = torch.gather(words, 1, (t - n - gap).clamp(0, n_max - 1))
        return dict(x=x, words=words, lengths=lengths, tgt=tgt, ans=turn)

    def train_loss(self, net, B, gen, n_sub):
        gap = int(self.gaps[self.u])
        self.u += 1
        b = self.batch(B, gen, self.lens, held=False, gap=gap)
        return self.loss(net, forward(net, b["x"], n_sub), b)

    @torch.no_grad()
    def test(self, net, length, n, n_sub=None, gap=MARK_GAP, reset=None):
        gen = torch.Generator(device=self.dev).manual_seed(424242 + 97 * length)     # the same words at every silence
        held = True if (length >= 2 and length in self.lens) else None
        b = self.batch(n, gen, [length], held, gap=gap)
        r = None if reset is None else (length + gap - 1, reset)                    # the last beat of the silence
        raw = forward(net, b["x"], lb.substeps(net, self) if n_sub is None else n_sub, reset=r)
        ok, right, asked, _ = self.score(net, raw, b)
        return dict(words_right_pct=round(100.0 * float(ok.float().mean()), 2),
                    symbols_right_pct=round(100.0 * right / max(1, asked), 2), n=n)

    def quick_eval(self, net, n=256):
        r, r0 = self.test(net, self.mark_len, n), self.test(net, self.mark_len, n, gap=0)
        return dict(words_right_pct=r["words_right_pct"], symbols_right_pct=r["symbols_right_pct"],
                    gap0_words_right_pct=r0["words_right_pct"])

    def final_eval(self, net, n=512):
        out = dict(hold={str(g): self.test(net, self.mark_len, n, gap=g) for g in HOLD},
                   by_length_at_2s={str(L): self.test(net, L, n) for L in self.lens})
        if net.kind == "circuit":
            out["at_8_steps_2s"] = self.test(net, self.mark_len, n, n_sub=8)
            out["reset_the_64_at_2s"] = self.test(net, self.mark_len, n, reset=net.slow)
            out["reset_the_192_at_2s"] = self.test(net, self.mark_len, n, reset=net.fast)
            out["reset_the_64_no_silence"] = self.test(net, self.mark_len, n, gap=0, reset=net.slow)
            out["reset_the_192_no_silence"] = self.test(net, self.mark_len, n, gap=0, reset=net.fast)
        return out


@torch.no_grad()
def time_constants(net, task, n=256):
    """Half-way through a 2 s silence after a 3-symbol word: each inner point's capacitor, total conductance and
    time constant (capacitor / total conductance), summarised for the 64 points and for the other 192."""
    gen = torch.Generator(device=task.dev).manual_seed(777)
    b = task.batch(n, gen, [3], True, gap=MARK_GAP)
    net.prepare()
    st = net.start(n)
    for t in range(3 + MARK_GAP // 2):
        st = net.beat(st, b["x"][:, t, 0], 4)
    P = net.P
    s = torch.sigmoid(torch.addcmul(P.b, P.a, st.repeat(1, 2)))
    G = (s.to(P.W.dtype) @ P.W.T).to(st.dtype) + P.g0
    tot = (G[:, :net.N] + G[:, net.N:]).double().mean(0)
    C = P.C.double()
    tau = C / tot
    out = {}
    for name, idx in (("the_64", net.slow), ("the_192", net.fast)):
        q = lambda v, p: round(float(torch.quantile(v[idx], p)), 4)       # noqa: E731
        out[name] = dict(capacitor_s=dict(min=q(C, 0.0), median=q(C, 0.5), max=q(C, 1.0)),
                         total_conductance=dict(p10=q(tot, 0.1), median=q(tot, 0.5), p90=q(tot, 0.9)),
                         time_constant_s=dict(p10=q(tau, 0.1), median=q(tau, 0.5), p90=q(tau, 0.9), max=q(tau, 1.0)))
    return out


# ------------------------------------------------------------------------------------ building and running
def build(version, seed, hid, dev, updates):
    torch.manual_seed(seed)                                     # the same order of events as lane_bench.main
    task = PauseTask(dev, seed, updates)
    if version == "gru":
        net = lb.GRUNet(task.n_in, hid, task.n_out, seed, dev)
    else:
        net = PauseNet(task.n_in, hid, task.n_out, seed, dev, version, lit=task.lit)
    return task, net


def recipe_args(name, seed, updates, hid, batch, eval_every, dev):
    return rc.options().parse_args([name, "--seed", str(seed), "--updates", str(updates), "--hid", str(hid),
                                    "--batch", str(batch), "--eval-every", str(eval_every), "--device", dev,
                                    "--rest-every", "0"])


def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cpu"
    # 1. version A is the bench's circuit exactly
    task, a_net = build("A", 1, 48 + N_SLOW, dev, 50)
    torch.manual_seed(1)
    ref = lb.CircuitNet(task.n_in, 48 + N_SLOW, task.n_out, 1, dev, lit=task.lit)
    same = all(torch.equal(p, q) for p, q in zip(a_net.parameters(), ref.parameters())) and torch.equal(a_net.gc.cap_min, ref.gc.cap_min)
    check("version A has exactly the bench circuit's starting values", same)

    # 2. B differs from A only in the 64 points' capacitors; C from B only in the 64 points' incoming links, pull-up and leak
    _, b_net = build("B", 1, 48 + N_SLOW, dev, 50)
    _, a2 = build("A", 1, 48 + N_SLOW, dev, 50)
    _, c_net = build("C", 1, 48 + N_SLOW, dev, 50)
    _, c32 = build("C32", 1, 48 + N_SLOW, dev, 50)
    slow = b_net.slow
    other = torch.ones(b_net.N, dtype=torch.bool)
    other[slow] = False
    pa, pb, pc = dict(a2.gc.named_parameters()), dict(b_net.gc.named_parameters()), dict(c_net.gc.named_parameters())
    only_caps = all(torch.equal(pa[k], pb[k]) for k in pa if k != "c") and torch.equal(pa["c"][other], pb["c"][other]) \
        and torch.equal(a2.gc.cap_min[other], b_net.gc.cap_min[other])
    check("B differs from A only in the 64 points' capacitors", only_caps)
    Cb, Ca = b_net.physical_fast().C.detach(), a2.physical_fast().C.detach()
    check("B's 64 capacitors are between 2 s and 18 s, the other inner points as in A",
          float(Cb[slow].min()) >= 2.0 and float(Cb[slow].max()) <= 18.0 and torch.equal(Cb[other], Ca[other]),
          f"(64: {float(Cb[slow].min()):.2f} to {float(Cb[slow].max()):.2f} s; A's largest {float(Ca.max()):.2f} s)")
    rows_same = all(torch.equal(pb[k][other], pc[k][other]) for k in ("w_up", "w_dn", "w_bias", "w_leak"))
    rows_diff = torch.allclose(pc["w_up"][slow], pb["w_up"][slow] - 1.8) and torch.allclose(pc["w_dn"][slow], pb["w_dn"][slow] - 1.8) \
        and bool((pc["w_bias"][slow] == -12).all()) and bool((pc["w_leak"][slow] == -12).all())
    rest_same = all(torch.equal(pb[k], pc[k]) for k in ("a", "b", "c"))
    check("C differs from B only in the 64 points' incoming links, pull-up and leak", rows_same and rows_diff and rest_same)
    check("C32 has C's starting values", all(torch.equal(p, q) for p, q in zip(c_net.parameters(), c32.parameters())))
    check("C keeps 64-bit voltages, the others 32-bit", c_net.sd == torch.float64 and c32.sd == b_net.sd == a2.sd == torch.float32)

    # 3. with no silence the task is the bench's copy task
    copy = lb.CopyTask(8, range(1, 5), dev, mark_len=3)
    g1, g2 = (torch.Generator(device=dev).manual_seed(5) for _ in range(2))
    b1, b2 = copy.batch(64, g1, copy.lens, False), task.batch(64, g2, task.lens, False, gap=0)
    check("with no silence the batch is CopyTask's batch", all(torch.equal(b1[k], b2[k]) for k in ("x", "words", "lengths", "tgt", "ans")))
    g3 = torch.Generator(device=dev).manual_seed(5)
    b3 = task.batch(64, g3, task.lens, False, gap=37)
    n = b3["lengths"]
    quiet = all(float(b3["x"][i, int(n[i]):int(n[i]) + 37].abs().sum()) == 0.0 for i in range(64))
    cue = all(bool((b3["x"][i, int(n[i]) + 37:2 * int(n[i]) + 37, 0, -1] == 1).all()) for i in range(64))
    check("a silence of 37 beats is silent on every lane and the cue follows it", quiet and cue and torch.equal(b3["words"], b1["words"]))
    check("the practice silences: one in five none, the rest 10 to 250 beats",
          0.15 < float((task.gaps == 0).mean()) < 0.25 and int(task.gaps[task.gaps > 0].min()) >= 10 and int(task.gaps.max()) <= 250,
          f"(none on {100 * float((PauseTask(dev, 1, 4000).gaps == 0).mean()):.0f}% of 4,000; mean {PauseTask(dev, 1, 4000).gaps.mean():.0f} beats)")

    # 4. the segmented run gives the same loss and gradients as the plain run
    for version in ("B", "C"):
        task4, net = build(version, 1, 48 + N_SLOW, dev, 50)
        net.refresh_rest()
        gen = torch.Generator(device=dev).manual_seed(9)
        b = task4.batch(16, gen, task4.lens, False, gap=45)
        loss_c = task4.loss(net, forward(net, b["x"], 2), b)
        grads_c = torch.autograd.grad(loss_c, list(net.parameters()), allow_unused=True)
        raw = lb.forward_open(net, b["x"].to(net.sd), 2)
        loss_p = task4.loss(net, raw, b)
        grads_p = torch.autograd.grad(loss_p, list(net.parameters()), allow_unused=True)
        worst = max(float((g - h).abs().max()) for g, h in zip(grads_c, grads_p) if g is not None)
        scale = max(float(h.abs().max()) for h in grads_p if h is not None)
        check(f"version {version}: segmented and plain runs agree", abs(float(loss_c) - float(loss_p)) < 1e-6 and worst <= 1e-5 * max(scale, 1e-12),
              f"(loss {float(loss_c):.6f} / {float(loss_p):.6f}, largest gradient difference {worst:.2e} of {scale:.2e})")

    # 5. a few updates of every version, and the final tests, at small size
    for version in VERSIONS:
        task5, net = build(version, 1, 48 + N_SLOW, dev, 12)
        if version == "gru":
            curve, _ = lb.train(net, task5, 12, 16, 1, lambda m: None, eval_every=6)
        else:
            a = recipe_args(version, 1, 12, 48 + N_SLOW, 16, 6, dev)
            net.refresh_rest()
            before = time_constants(net, task5, n=32)
            curve, _, _, _, _ = rc.train(net, task5, a, lambda m: None)
        fin = task5.test(net, 3, 32, gap=30)
        extra = ""
        if version != "gru":
            tc = time_constants(net, task5, n=32)
            fin2 = task5.test(net, 3, 32, gap=30, reset=net.slow)
            extra = f", the 64: time constant median {tc['the_64']['time_constant_s']['median']} s (before {before['the_64']['time_constant_s']['median']} s), reset test {fin2['words_right_pct']}"
        check(f"version {version}: trains and tests", math.isfinite(curve[-1]["loss"]) and task5.u == 12,
              f"(loss {curve[-1]['loss']}, words {fin['words_right_pct']}{extra})")
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def bench():
    """Time and memory of one practice update at the longest silence (5 s), full size. For planning only."""
    import os
    import psutil
    proc = psutil.Process(os.getpid())
    for version in ("A", "C"):
        task, net = build(version, 1, 256, "cpu", 10)
        net.refresh_rest()
        gen = torch.Generator(device="cpu").manual_seed(1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-9)
        for gap in (60, 250):
            for n_sub in (2, 4):
                b = task.batch(128, gen, task.lens, False, gap=gap)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss = task.loss(net, forward(net, b["x"], n_sub), b)
                loss.backward()
                print(f"bench {version}: silence {gap} beats, {n_sub} steps per beat: {time.perf_counter() - t0:.2f} s, "
                      f"memory {proc.memory_info().rss / 2 ** 30:.2f} GB (peak {proc.memory_info().peak_wset / 2 ** 30:.2f})", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("selftest", "bench"):
        torch.set_num_threads(2)
        sys.exit(selftest() if sys.argv[1] == "selftest" else bench())
    ap = argparse.ArgumentParser()
    ap.add_argument("version", choices=VERSIONS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=str(HERE / "results" / "step2"))
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def say(msg):
        print(msg, flush=True)

    task, net = build(o.version, o.seed, o.hid, o.device, o.updates)
    say(f"[step2 {o.version} s{o.seed}] lanes in {task.n_in}, out {task.n_out}, size {net.size():,}, {o.updates} updates, "
        f"practice silences: none on {int((task.gaps[:o.updates] == 0).sum())}, mean {task.gaps[:o.updates].mean():.1f} beats, "
        f"longest {int(task.gaps[:o.updates].max())}")
    res = dict(step=2, version=o.version, seed=o.seed, updates=o.updates, batch=o.batch, inner_points=o.hid, device=o.device,
               size=net.size(), mark_silence_beats=MARK_GAP, practice_silences=dict(
                   none=int((task.gaps[:o.updates] == 0).sum()), mean_beats=round(float(task.gaps[:o.updates].mean()), 2),
                   longest_beats=int(task.gaps[:o.updates].max())))
    if o.version == "gru":
        curve, secs = lb.train(net, task, o.updates, o.batch, o.seed, say)
    else:
        a = recipe_args(o.version, o.seed, o.updates, o.hid, o.batch, 100, o.device)
        net.refresh_rest()
        res["time_constants_before"] = time_constants(net, task)
        say(f"  before practice: {json.dumps(res['time_constants_before'])}")
        curve, secs, _, _, trace = rc.train(net, task, a, say)
        res["time_constants_after"] = time_constants(net, task)
        res["trace"] = trace
        say(f"  after practice:  {json.dumps(res['time_constants_after'])}")
    assert task.u == o.updates
    w_dir = out_dir / "weights"                                  # kept on this PC only, for looking inside afterwards
    w_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), rest=getattr(net, "rest", None)), w_dir / f"{o.version}_s{o.seed}.pt")
    t0 = time.perf_counter()
    res.update(seconds=round(secs, 1), curve=curve, final=task.final_eval(net))
    res["final_test_seconds"] = round(time.perf_counter() - t0, 1)
    path = out_dir / f"{o.version}_s{o.seed}.json"
    path.write_text(json.dumps(res), encoding="utf-8")
    say(f"  => [step2 {o.version} s{o.seed}] {secs:.0f}s hold curve (words right): "
        + " ".join(f"{g}:{res['final']['hold'][str(g)]['words_right_pct']:.0f}" for g in HOLD))
    say("exit=0")


if __name__ == "__main__":
    main()
