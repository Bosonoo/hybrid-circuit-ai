"""CS2d: what in ChatGPT's looped layer lets it learn the cups game? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs2d_what_matters.txt (3:08 am Sydney time).

ChatGPT's SX test (branch chatgpt-v1, shared_board/chatgpt/round2/switches.py and pulse.py, commit 8832195) reports
a looped layer of 154 cells that learns CS1's cups game on every seed. This script rebuilds that layer (its arm D)
from a reading of those two files, without importing or running them, and then takes one thing away at a time:
  D0  the rebuild, unchanged                 D3  cells of the same kind read the answer (no linear readout)
  D1  soft signals (gain 9 a volt)           D4  every cell starts fast (no slow cells)
  D2  plain lanes (no learned input layer)   D5  D2, D3 and D4 together
The cell, its starting values and the idea of the layer are ChatGPT's. The streams, the practice and the tests are
CS1's own code (SX used the same streams and practice). Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u circuit_state2d.py check
  python -I -B -u circuit_state2d.py run --arm D0 --seed 1
  python -I -B -u circuit_state2d.py all [--jobs 18]
  python -I -B -u circuit_state2d.py digest
"""
import argparse
import functools
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_state as cs  # noqa: E402
import circuit_state2 as c2  # noqa: E402
import circuit_state2b as c2b  # noqa: E402

OUT = HERE / "results" / "circuit_state2d"
TASK = "SHELL"
ARMS = {"D0": {}, "D1": dict(soft=True), "D2": dict(lanes=True), "D3": dict(cells_out=True), "D4": dict(fast=True),
        "D5": dict(lanes=True, cells_out=True, fast=True)}
SEEDS = cs.SEEDS
UPDATES = cs.UPDATES
FAR = cs.FAR
D0_WIDTH, D0_COUNT = 154, 87205
SOFT_GAIN = 9.0                                            # a soft gate's gain a volt, in our units
# From ChatGPT's result files SX_D1..3_result.json as read on 15 December: the loss at updates 250, 500, ... 2,000 and
# the fingerprint of the practice streams.
SX_LOSS = {1: [0.934085, 0.887314, 0.898301, 0.015528, 0.003219, 0.002344, 0.001813, 0.001618],
           2: [0.932576, 0.86762, 0.007998, 0.002081, 0.001225, 0.000983, 0.000858, 0.00075],
           3: [0.938886, 0.891268, 0.003532, 0.001644, 0.001112, 0.000809, 0.000662, 0.000659]}
SX_PRACTICE = {1: "aed88573271b3c678f7d2f39", 2: "5eca362dafa21c6dff3a1112", 3: "fc8546db871e77cabb94c2cc"}


class DLayer(nn.Module):
    """The looped layer of ChatGPT's SX arm D, rebuilt. Voltages are kept as x = 2V - 1. A link is a matched pair of
    conductances g (1 + tanh(w) s) and g (1 - tanh(w) s) to the two rails, s being the source's signal in -1..1, so
    a link can push either way and no conductance is negative. A cell steps once an event:
    x <- hold x + (1 - hold) (high - low) / (high + low), hold = exp(-(high + low) speed). Its signal is
    tanh(slope x), slope = 3.8 sqrt(sources). Every cell's signal is a source for every cell at the next event."""

    def __init__(self, seed, width, soft=False, lanes=False, cells_out=False, fast=False):
        super().__init__()
        torch.manual_seed(seed * 7 + 3)                      # SX's seeding, and SX's order of starting values
        self.width, self.lanes, self.cells_out, self.cut = width, lanes, cells_out, False
        source = 5 if lanes else 32
        if not lanes:
            self.receive = nn.Linear(5, source)
        m = self.n = source + width
        self.logit_g = nn.Parameter(torch.randn(width, m) * .45)
        self.pair = nn.Parameter(torch.randn(2, width, m) * .8)
        self.rest = nn.Parameter(torch.randn(2, width) * .1)
        self.log_speed = nn.Parameter(torch.full((width,), 1.7) if fast else torch.linspace(-.05, 1.7, width))
        self.sharp = nn.Parameter(torch.zeros(width))
        self.k_slope = (SOFT_GAIN / 4.0) / math.sqrt(m) if soft else 3.8
        if cells_out:
            self.o_logit_g = nn.Parameter(torch.randn(3, width) * .45)
            self.o_pair = nn.Parameter(torch.randn(2, 3, width) * .8)
            self.o_rest = nn.Parameter(torch.randn(2, 3) * .1)
            self.beta = nn.Parameter(torch.tensor(8.0))
        else:
            self.output = nn.Linear(width, 3)

    def trainable(self):
        return sum(p.numel() for p in self.parameters())

    def physical(self):
        g = self.logit_g.sigmoid() / self.n
        w = (g[None] * self.pair.tanh()).flatten(0, 1)
        base = g.sum(-1)[None] + self.rest.sigmoid() / math.sqrt(self.n)
        speed = self.log_speed.clamp(-6, 5).exp()
        slope = (self.k_slope * math.sqrt(self.n)) * self.sharp.clamp(-2, 2).exp()
        return w, base.flatten(), speed, slope

    @staticmethod
    def step(x_in, v, signal, params):
        w, bias, speed, slope = params
        high, low = F.linear(torch.cat((x_in, signal), -1), w, bias).chunk(2, -1)
        total = high + low
        hold = torch.exp(-total * speed)
        v = hold * v + (1 - hold) * ((high - low) / total)
        return v, (v * slope).tanh()

    def sources(self, events):
        return 2.0 * events - 1.0 if self.lanes else self.receive(events).tanh()

    def forward(self, events):
        cur = self.sources(events.float())
        params = self.physical()
        v = cur.new_zeros(cur.shape[0], self.width)
        signal, history = v, []
        for x in cur.unbind(1):
            v, signal = self.step(x, v, torch.zeros_like(signal) if self.cut else signal, params)
            history.append(signal)
        H = torch.stack(history, 1)
        if not self.cells_out:
            return self.output(H)
        g = self.o_logit_g.sigmoid() / self.width
        w = (g[None] * self.o_pair.tanh()).flatten(0, 1)
        bias = (g.sum(-1)[None] + self.o_rest.sigmoid() / math.sqrt(self.width)).flatten()
        high, low = F.linear(H, w, bias).chunk(2, -1)
        return self.beta * 0.5 * (1.0 + (high - low) / (high + low))     # the output cells' settled volts, times beta


@functools.lru_cache(maxsize=None)
def width_of(arm):
    if arm == "D0":
        return D0_WIDTH
    return min(range(120, 201), key=lambda w: abs(DLayer(1, w, **ARMS[arm]).trainable() - D0_COUNT))


def make(arm, seed):
    return DLayer(seed, width_of(arm), **ARMS[arm])


def loop_radius(net, B=16, warm=12):
    """CS2c's number for this layer: the spectral radius of d(voltages after an event) / d(voltages before it), the
    mean over B states reached after `warm` events of random cups streams."""
    rng = np.random.default_rng([0, 78, cs.TASKS.index(TASK)])
    X = torch.from_numpy(cs.streams(TASK, B, warm + 1, rng)[0])
    with torch.no_grad():
        cur, params = net.sources(X), net.physical()
        v = torch.zeros(B, net.width)
        sig = v
        for t in range(warm):
            v, sig = net.step(cur[:, t], v, sig, params)
    rad = []
    for b in range(B):
        def f(u):
            return net.step(cur[b, warm], u, (u * params[3]).tanh(), params)[0]
        J = torch.autograd.functional.jacobian(f, v[b].clone())
        rad.append(torch.linalg.eigvals(J).abs().max().item())
    return round(float(np.mean(rad)), 4)


def train(arm, seed, updates=UPDATES, quiet=False):
    """CS1's practice (circuit_state.train's steps), which is also SX's. Beside CS1's log of mean losses it keeps the
    single loss at every 250th update, as SX's script does, and a fingerprint of the practice streams made as SX's."""
    net = make(arm, seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    rng = np.random.default_rng([seed, 31, cs.TASKS.index(TASK)])
    fp = hashlib.blake2b(digest_size=12)
    if not quiet:
        print(f"circuit_state2d {arm} s{seed}: {net.trainable():,} trainable, {net.width} cells; {updates} updates of "
              f"{cs.B_TRAIN} streams x {cs.T_TRAIN} beats, lr 0.02", flush=True)
    log, ckpt, recent, t0 = [], [], [], time.perf_counter()
    for u in range(updates):
        X, y, sym = cs.streams(TASK, cs.B_TRAIN, cs.T_TRAIN, rng)
        fp.update(sym.tobytes())
        X, y = torch.from_numpy(X), torch.from_numpy(y)
        for g in opt.param_groups:
            g["lr"] = 0.02 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        logits = net(X)
        loss = F.cross_entropy(logits.reshape(-1, 3), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        recent.append([loss.item(), (logits.detach().argmax(-1) == y).float().mean().item()])
        if (u + 1) % 250 == 0:
            ckpt.append([u + 1, round(loss.item(), 6)])
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, loss=round(float(a[0]), 4), right_pct=round(100 * float(a[1]), 2)))
            if not quiet:
                print(f"{time.strftime('%H:%M:%S')} {arm} s{seed} update {u + 1:5d}/{updates}  loss {a[0]:.4f} "
                      f"({100 * a[1]:.2f}% right)  {(time.perf_counter() - t0) / (u + 1):.3f} s/update", flush=True)
    return net, log, ckpt, fp.hexdigest(), round(time.perf_counter() - t0, 1)


def run(arm, seed):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    start = loop_radius(make(arm, seed))
    net, log, ckpt, fp, seconds = train(arm, seed)
    res = dict(task=TASK, arm=arm, seed=seed, updates=UPDATES, trainable=net.trainable(), width=net.width,
               start_radius=start, end_radius=loop_radius(net), bands=cs.bench(net, TASK),
               bands_cut=cs.bench(net, TASK, cut=True), long=c2b.long_test(net, TASK), log=log, checkpoints=ckpt,
               practice=fp, seconds=seconds, torch=torch.__version__)
    (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[{arm} s{seed}] start {start} bands {res['bands']} loop cut {res['bands_cut']} long {res['long']}", flush=True)


def run_all(jobs):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo = [(a, s) for a in ARMS for s in SEEDS if not (OUT / f"{a}_s{s}.json").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live, bad = [], 0
    while todo or live:
        while todo and len(live) < jobs:
            a, s = todo.pop(0)
            log = open(OUT / "logs" / f"{a}_s{s}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_state2d.py"), "run", "--arm", a, "--seed", str(s)]
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log, (a, s)))
        time.sleep(3)
        for item in list(live):
            p, log, nm = item
            if p.poll() is not None:
                log.close()
                live.remove(item)
                bad += p.returncode != 0
                print(f"{time.strftime('%H:%M:%S')} ended rc={p.returncode} {nm}; {len(todo)} waiting, "
                      f"{len(live)} running", flush=True)
    print(f"{time.strftime('%H:%M:%S')} all ended; {bad} with a non-zero return code", flush=True)


# ------------------------------------------------------------------------------------ the digest and the marks
NAMES = {"D0": "the rebuild", "D1": "soft signals", "D2": "plain lanes", "D3": "cells read the answer",
         "D4": "all cells fast", "D5": "lanes + cells + fast"}


def digest():
    res = {}
    for p in sorted(OUT.glob("D*_s*.json")):
        r = json.loads(p.read_text())
        res[(r["arm"], r["seed"])] = r
    lines = ["CS2d (circuit_state2d.py; pass_marks_cs2d_what_matters.txt): what in ChatGPT's looped layer lets it learn "
             "the cups game?",
             f"Per cent of beats with the right state, by band of beats, on {cs.B_TEST} fresh streams of {cs.T_TEST} "
             f"beats (bench seed {cs.BENCH_SEED}); CS1's cups game and practice ({UPDATES} updates).",
             "'start', 'end': how much of what the loop holds survives one event (spectral radius), before and after "
             "practice. 'cut': the loop cut, beats 129-256.",
             f"'long': {cs.B_TEST} fresh streams of {c2b.LONG_T} beats, per cent right on beats "
             f"{c2b.LONG_T // 2 + 1}-{c2b.LONG_T}; 'whole': streams right on every beat.",
             "",
             "arm seed cells trainable  start    end   1-32  33-64 65-128 129-256     cut    loss <0.05 at    long whole "
             "s/update  what"]
    for a in ARMS:
        for s in SEEDS:
            if (a, s) not in res:
                continue
            r = res[(a, s)]
            b = r["bands"]
            fu = c2.first_under(r["log"])
            lines.append(f"{a:3s} {s:4d} {r['width']:5d} {r['trainable']:9,d} {r['start_radius']:6.3f} "
                         f"{r['end_radius']:6.3f} {b['1-32']:6.2f} {b['33-64']:6.2f} {b['65-128']:6.2f} {b[FAR]:7.2f} "
                         f"{r['bands_cut'][FAR]:7.2f} {r['log'][-1]['loss']:7.4f} {(str(fu) if fu else '-'):>8s} "
                         f"{r['long']['late_pct']:7.2f} {r['long']['perfect_streams']:5d} "
                         f"{r['seconds'] / r['updates']:8.3f}  {NAMES[a]}")
    lines += ["", "THE REBUILD AGAINST CHATGPT'S OWN RUNS (loss at updates 250, 500, ... 2,000; practice fingerprint)"]
    for s in SEEDS:
        if ("D0", s) in res:
            r = res[("D0", s)]
            mine = [c[1] for c in r["checkpoints"]]
            lines.append(f"  seed {s}  mine    {mine}")
            lines.append(f"          ChatGPT {SX_LOSS[s]}")
            lines.append(f"          practice streams: {'the same fingerprint' if r['practice'] == SX_PRACTICE[s] else 'A DIFFERENT fingerprint'}"
                         f" ({r['practice']})")
    far = lambda a: [res[(a, s)]["bands"][FAR] for s in SEEDS if (a, s) in res]  # noqa: E731
    word = lambda v: "not all seeds in" if len(v) < len(SEEDS) else "PASS" if all(x >= 90.0 for x in v) else "FAIL"  # noqa: E731
    lines += ["", "MARKS (each on every one of seeds 1-3; at least 90% on beats 129-256)"]
    for a, m in zip(ARMS, ("R0", "M1", "M2", "M3", "M4", "M5")):
        lines.append(f"  {m}  {a} ({NAMES[a]}) FAR {far(a)}: {word(far(a))}")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    rng = np.random.default_rng(5)
    X = torch.from_numpy(cs.streams(TASK, 8, 12, rng)[0])
    # 1. sizes: the rebuild has ChatGPT's count, and every arm is within 1% of it
    n = {a: make(a, 1).trainable() for a in ARMS}
    say("1. the rebuild has the trainable count in ChatGPT's result files", n["D0"] == D0_COUNT, f"{n['D0']:,}")
    say("1. every arm within 1% of it", max(n.values()) / min(n.values()) < 1.01,
        ", ".join(f"{a} {v:,} ({width_of(a)} cells)" for a, v in n.items()))
    # 2. the practice streams have the fingerprint in ChatGPT's result files (first 2,000 batches of seed 1)
    r = np.random.default_rng([1, 31, cs.TASKS.index(TASK)])
    fp = hashlib.blake2b(digest_size=12)
    for _ in range(UPDATES):
        fp.update(cs.streams(TASK, cs.B_TRAIN, cs.T_TRAIN, r)[2].tobytes())
    say("2. seed 1's practice streams have the fingerprint in ChatGPT's result file", fp.hexdigest() == SX_PRACTICE[1],
        fp.hexdigest())
    # 3. outputs are causal, the loop is read, and cut it is not
    for a in ARMS:
        net = make(a, 3)
        with torch.no_grad():
            z = net(X)
            causal = torch.allclose(z[:, :6], net(X[:, :6]), atol=1e-5)
            net.cut = True
            zc = net(X)
            net.cut = False
        say(f"3. {a}: an answer depends on earlier events only, and cutting the loop changes it", causal
            and (z - zc).abs().max().item() > 1e-4 and z.shape == (8, 12, 3))
    # 4. the starting loop strength
    for a in ARMS:
        rad = loop_radius(make(a, 1))
        # with soft signals what is left is the slow cells' own memory (the slowest keep about a third an event)
        say(f"4. {a} seed 1: starting loop strength", (rad < 0.5) if a == "D1" else (0.8 < rad < 1.2), f"{rad}")
    # 5. one update: finite everywhere
    for a in ARMS:
        net = make(a, 2)
        Xb, yb, _ = cs.streams(TASK, 16, 16, rng)
        loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
        loss.backward()
        say(f"5. {a}: one update is finite", all(p.grad is not None and torch.isfinite(p.grad).all()
                                                  for p in net.parameters()), f"loss {loss.item():.4f}")
    # 6. timing, and the first checkpoint of the rebuild against ChatGPT's (250 updates of seed 1)
    torch.set_num_threads(1)
    net = make("D0", 1)
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    r = np.random.default_rng([1, 31, cs.TASKS.index(TASK)])
    t0 = time.perf_counter()
    for u in range(250):
        Xb, yb, _ = cs.streams(TASK, cs.B_TRAIN, cs.T_TRAIN, r)
        for g in opt.param_groups:
            g["lr"] = 0.02 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / UPDATES)))
        loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    dt = (time.perf_counter() - t0) / 250
    print(f"  the rebuild's loss at update 250, seed 1: {loss.item():.6f} (ChatGPT's result file: {SX_LOSS[1][0]}); "
          f"{dt:.3f} s an update on one thread ({dt * UPDATES / 60:.1f} min for {UPDATES})", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--arm", choices=tuple(ARMS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=18)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.arm, a.seed)
    elif a.cmd == "all":
        run_all(a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
