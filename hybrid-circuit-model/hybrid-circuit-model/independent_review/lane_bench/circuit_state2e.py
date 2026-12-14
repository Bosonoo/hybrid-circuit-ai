"""CS2e: can a looped layer made of cells alone learn the cups game? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs2e_cells_only.txt (3:31 am Sydney time).

CS2d rebuilt the looped layer of ChatGPT's SX test and found that it leans on two weighted-sum layers: a learned
input layer and a linear readout. Here:
  E1   cells from end to end: the five lanes feed 32 input cells of the same kind, those feed the looped layer, and
       three output cells read it (CS2d's D3 readout). No weighted-sum layer anywhere.
  D2, D3, D5   CS2d's arms, unchanged, with three times the practice.
The cell and the looped layer are ChatGPT's (see circuit_state2d.py). The streams, the practice and the tests are
CS1's own code. Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u circuit_state2e.py check
  python -I -B -u circuit_state2e.py run --arm E1|D2|D3|D5 --seed 1 --updates 2000|6000
  python -I -B -u circuit_state2e.py all [--jobs 15]
  python -I -B -u circuit_state2e.py digest
"""
import argparse
import functools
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
import circuit_state2d as c2d  # noqa: E402

OUT = HERE / "results" / "circuit_state2e"
TASK = c2d.TASK
SEEDS = cs.SEEDS
SHORT, LONG = 2000, 6000
FAR = cs.FAR
N_IN = 32
PLAN = ([("E1", s, SHORT) for s in SEEDS] + [(a, s, LONG) for a in ("E1", "D2", "D3", "D5") for s in SEEDS])
MARKS = (("C1", "E1", SHORT), ("C2", "E1", LONG), ("T2", "D2", LONG), ("T3", "D3", LONG), ("T5", "D5", LONG))
NAMES = {"E1": "cells from end to end", "D2": "plain lanes", "D3": "cells read the answer",
         "D5": "lanes + cells + fast"}


class ELayer(c2d.DLayer):
    """CS2d's rebuilt looped layer with cells in place of both weighted-sum layers. Input cells: N_IN cells of the same
    kind (matched-pair links from the five lanes, on = +1 and off = -1; no loop), each at its settled voltage for the
    event and read through tanh(3.8 sqrt(5) x). Output cells: CS2d's D3."""

    def __init__(self, seed, width):
        nn.Module.__init__(self)
        torch.manual_seed(seed * 7 + 3)
        self.width, self.lanes, self.cells_out, self.cut = width, False, True, False
        self.i_logit_g = nn.Parameter(torch.randn(N_IN, 5) * .45)
        self.i_pair = nn.Parameter(torch.randn(2, N_IN, 5) * .8)
        self.i_rest = nn.Parameter(torch.randn(2, N_IN) * .1)
        self.i_sharp = nn.Parameter(torch.zeros(N_IN))
        m = self.n = N_IN + width
        self.logit_g = nn.Parameter(torch.randn(width, m) * .45)
        self.pair = nn.Parameter(torch.randn(2, width, m) * .8)
        self.rest = nn.Parameter(torch.randn(2, width) * .1)
        self.log_speed = nn.Parameter(torch.linspace(-.05, 1.7, width))
        self.sharp = nn.Parameter(torch.zeros(width))
        self.k_slope = 3.8
        self.o_logit_g = nn.Parameter(torch.randn(3, width) * .45)
        self.o_pair = nn.Parameter(torch.randn(2, 3, width) * .8)
        self.o_rest = nn.Parameter(torch.randn(2, 3) * .1)
        self.beta = nn.Parameter(torch.tensor(8.0))

    def sources(self, events):
        x = 2.0 * events - 1.0
        g = self.i_logit_g.sigmoid() / 5.0
        w = (g[None] * self.i_pair.tanh()).flatten(0, 1)
        bias = (g.sum(-1)[None] + self.i_rest.sigmoid() / math.sqrt(5.0)).flatten()
        high, low = F.linear(x, w, bias).chunk(2, -1)
        slope = (3.8 * math.sqrt(5.0)) * self.i_sharp.clamp(-2, 2).exp()
        return (((high - low) / (high + low)) * slope).tanh()


@functools.lru_cache(maxsize=None)
def width_e1():
    return min(range(120, 201), key=lambda w: abs(ELayer(1, w).trainable() - c2d.D0_COUNT))


def make(arm, seed):
    return ELayer(seed, width_e1()) if arm == "E1" else c2d.make(arm, seed)


def train(arm, seed, updates, quiet=False):
    """circuit_state2d.train's steps (CS1's practice), with this script's networks and a chosen number of updates."""
    net = make(arm, seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    rng = np.random.default_rng([seed, 31, cs.TASKS.index(TASK)])
    if not quiet:
        print(f"circuit_state2e {arm} s{seed}: {net.trainable():,} trainable, {net.width} cells; {updates} updates of "
              f"{cs.B_TRAIN} streams x {cs.T_TRAIN} beats, lr 0.02", flush=True)
    log, recent, t0 = [], [], time.perf_counter()
    for u in range(updates):
        X, y, _ = cs.streams(TASK, cs.B_TRAIN, cs.T_TRAIN, rng)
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
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            recent = []
            log.append(dict(update=u + 1, loss=round(float(a[0]), 4), right_pct=round(100 * float(a[1]), 2)))
            if not quiet:
                print(f"{time.strftime('%H:%M:%S')} {arm} s{seed} update {u + 1:5d}/{updates}  loss {a[0]:.4f} "
                      f"({100 * a[1]:.2f}% right)  {(time.perf_counter() - t0) / (u + 1):.3f} s/update", flush=True)
    return net, log, round(time.perf_counter() - t0, 1)


def run(arm, seed, updates):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    start = c2d.loop_radius(make(arm, seed))
    net, log, seconds = train(arm, seed, updates)
    res = dict(task=TASK, arm=arm, seed=seed, updates=updates, trainable=net.trainable(), width=net.width,
               start_radius=start, end_radius=c2d.loop_radius(net), bands=cs.bench(net, TASK),
               bands_cut=cs.bench(net, TASK, cut=True), long=c2b.long_test(net, TASK), log=log, seconds=seconds)
    (OUT / f"{arm}_s{seed}_u{updates}.json").write_text(json.dumps(res, indent=1))
    print(f"[{arm} s{seed} u{updates}] start {start} bands {res['bands']} loop cut {res['bands_cut']} long "
          f"{res['long']}", flush=True)


def run_all(jobs):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo = [r for r in PLAN if not (OUT / f"{r[0]}_s{r[1]}_u{r[2]}.json").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live, bad = [], 0
    while todo or live:
        while todo and len(live) < jobs:
            a, s, u = todo.pop(0)
            log = open(OUT / "logs" / f"{a}_s{s}_u{u}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_state2e.py"), "run", "--arm", a, "--seed", str(s),
                   "--updates", str(u)]
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log,
                         (a, s, u)))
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


def digest():
    res = {}
    for p in sorted(OUT.glob("*_s*_u*.json")):
        r = json.loads(p.read_text())
        res[(r["arm"], r["seed"], r["updates"])] = r
    lines = ["CS2e (circuit_state2e.py; pass_marks_cs2e_cells_only.txt): can a looped layer made of cells alone learn the "
             "cups game?",
             f"Per cent of beats with the right state, by band of beats, on {cs.B_TEST} fresh streams of {cs.T_TEST} "
             f"beats (bench seed {cs.BENCH_SEED}); CS1's cups game and practice.",
             "'start', 'end': how much of what the loop holds survives one event (spectral radius), before and after "
             "practice. 'cut': the loop cut, beats 129-256.",
             f"'long': {cs.B_TEST} fresh streams of {c2b.LONG_T} beats, per cent right on beats "
             f"{c2b.LONG_T // 2 + 1}-{c2b.LONG_T}; 'whole': streams right on every beat.",
             "",
             "arm seed updates cells trainable  start    end   1-32  33-64 65-128 129-256     cut    loss <0.05 at    long "
             "whole s/update  what"]
    for key in PLAN:
        if key not in res:
            continue
        r = res[key]
        a, s, u = key
        b = r["bands"]
        fu = c2.first_under(r["log"])
        lines.append(f"{a:3s} {s:4d} {u:7d} {r['width']:5d} {r['trainable']:9,d} {r['start_radius']:6.3f} "
                     f"{r['end_radius']:6.3f} {b['1-32']:6.2f} {b['33-64']:6.2f} {b['65-128']:6.2f} {b[FAR]:7.2f} "
                     f"{r['bands_cut'][FAR]:7.2f} {r['log'][-1]['loss']:7.4f} {(str(fu) if fu else '-'):>8s} "
                     f"{r['long']['late_pct']:7.2f} {r['long']['perfect_streams']:5d} {r['seconds'] / u:8.3f}  {NAMES[a]}")
    lines += ["", "MARKS (each on every one of seeds 1-3; at least 90% on beats 129-256)"]
    for m, a, u in MARKS:
        v = [res[(a, s, u)]["bands"][FAR] for s in SEEDS if (a, s, u) in res]
        word = "not all seeds in" if len(v) < len(SEEDS) else "PASS" if all(x >= 90.0 for x in v) else "FAIL"
        lines.append(f"  {m}  {a} ({NAMES[a]}), {u} updates, FAR {v}: {word} ({sum(x >= 90.0 for x in v)} of {len(v)} "
                     "seeds at 90% or more)")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text)


def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    rng = np.random.default_rng(5)
    X = torch.from_numpy(cs.streams(TASK, 8, 12, rng)[0])
    n = {a: make(a, 1).trainable() for a in ("E1", "D2", "D3", "D5")}
    say("1. every arm within 1% of the rebuild's count", max(n.values()) / c2d.D0_COUNT < 1.01
        and min(n.values()) / c2d.D0_COUNT > 0.99, ", ".join(f"{a} {v:,}" for a, v in n.items())
        + f"; E1 has {width_e1()} looped cells and {N_IN} input cells")
    net = make("E1", 3)
    names = {k for k, _ in net.named_parameters()}
    say("2. E1 has no weighted-sum layer: no 'receive' and no 'output'", not any(k.startswith(("receive", "output"))
                                                                               for k in names), f"{sorted(names)}")
    with torch.no_grad():
        z = net(X)
        causal = torch.allclose(z[:, :6], net(X[:, :6]), atol=1e-5)
        net.cut = True
        zc = net(X)
        net.cut = False
        src = net.sources(X)
    say("3. E1: answers depend on earlier events only; cutting the loop changes them; the input cells' signals lie in "
        "-1..1 and differ from symbol to symbol", causal and (z - zc).abs().max().item() > 1e-4
        and src.abs().max().item() <= 1.0 and src.std(1).mean().item() > 0.05,
        f"mean size of an input cell's signal {src.abs().mean().item():.2f}")
    Xb, yb, _ = cs.streams(TASK, 16, 16, rng)
    net = make("E1", 2)
    loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
    loss.backward()
    say("4. E1: one update is finite and reaches the input cells", all(p.grad is not None and torch.isfinite(p.grad).all()
                                                                      for p in net.parameters())
        and net.i_pair.grad.abs().sum().item() > 0, f"loss {loss.item():.4f}")
    rad = c2d.loop_radius(make("E1", 1))
    say("5. E1 seed 1: starting loop strength between 0.8 and 1.2", 0.8 < rad < 1.2, f"{rad}")
    say("6. 15 planned runs, none twice", len(PLAN) == 15 and len(set(PLAN)) == 15)
    torch.set_num_threads(1)
    net = make("E1", 1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-9)
    t0 = time.perf_counter()
    for _ in range(20):
        Xb, yb, _ = cs.streams(TASK, cs.B_TRAIN, cs.T_TRAIN, rng)
        loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    dt = (time.perf_counter() - t0) / 20
    print(f"  timing E1: {dt:.3f} s an update on one thread ({dt * SHORT / 60:.1f} min for {SHORT}, "
          f"{dt * LONG / 60:.1f} min for {LONG})", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--arm", choices=("E1", "D2", "D3", "D5"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=SHORT)
    ap.add_argument("--jobs", type=int, default=15)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.arm, a.seed, a.updates)
    elif a.cmd == "all":
        run_all(a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
