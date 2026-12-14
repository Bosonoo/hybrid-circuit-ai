"""CS2f: does the cells-only build learn the cups game in our own cell? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs2f_our_cell.txt (3:46 am Sydney time).

CS2e: a network of cells alone (input cells, a looped layer, output cells, all ChatGPT's kind of cell) learns the cups
game on every seed at 6,000 updates. Here the same build is made of layered.py's cell and run by CS1's forward pass:
  F1   five lanes -> 32 input cells -> one looped layer -> output cells, with CS2c's lively gates on both layers
  F0   LPv of CS2c (one looped layer, lanes straight in), unchanged, with three times the practice
The streams, the practice and the tests are CS1's own code. Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u circuit_state2f.py check
  python -I -B -u circuit_state2f.py run --arm F1|F0 --seed 1 --updates 2000|6000
  python -I -B -u circuit_state2f.py all [--jobs 9]
  python -I -B -u circuit_state2f.py digest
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_state as cs  # noqa: E402
import circuit_state2 as c2  # noqa: E402
import circuit_state2b as c2b  # noqa: E402
import circuit_state2c as c2c  # noqa: E402

OUT = HERE / "results" / "circuit_state2f"
TASK = "SHELL"
SEEDS = cs.SEEDS
SHORT, LONG = 2000, 6000
FAR = cs.FAR
N_IN = 32
GAIN_K = c2c.GAIN_K
PLAN = ([("F1", s, SHORT) for s in SEEDS] + [("F1", s, LONG) for s in SEEDS] + [("F0", s, LONG) for s in SEEDS])
MARKS = (("G1", "F1", LONG), ("G2", "F1", SHORT), ("G0", "F0", LONG))
NAMES = {"F1": "input cells, looped layer, output cells", "F0": "LPv: lanes straight into the looped layer"}


def bare(seed, n):
    """CS2b's class with one layer of 32 under a loop layer of n, three sets of links switched off, fast input
    cells. CS1's starting values; no lively gates yet."""
    net = c2b.WideLoop(TASK, seed, [N_IN], n)
    NC = net.NC
    A, C, O = net.layers[0], net.layers[1], net.Lout
    with torch.no_grad():
        d = A.d_in                                           # sources: lanes, register
        A.mask[:, NC:d] = 0.0                                # the input cells do not see the loop
        A.mask[:, d + NC:] = 0.0
        d = C.d_in                                           # sources: lanes, input cells, register
        C.mask[:, :NC] = 0.0                                 # the looped cells see the lanes only through the input cells
        C.mask[:, d:d + NC] = 0.0
        d = O.d_in                                           # sources: lanes, input cells, looped cells
        O.mask[:, :NC + N_IN] = 0.0                          # the output cells read the looped layer only
        O.mask[:, d:d + NC + N_IN] = 0.0
    cs._set_cap(A, 0.002, 0.006, torch.Generator().manual_seed(seed * 67 + 17))
    return net


def levels(net, seed):
    """Each cell's mean voltage at the end of beats 5 to 12 on 64 random streams, layer by layer. No answers used.
    (circuit_state2c.rest_levels, for every layer.)"""
    rng = np.random.default_rng([seed, 77, cs.TASKS.index(TASK)])
    X = torch.from_numpy(cs.streams(TASK, c2c.CAL_B, c2c.CAL_BEATS, rng)[0])
    acc = [[] for _ in net.widths]
    with torch.no_grad():
        v_in, vs, vo = c2c._rest(net, c2c.CAL_B)
        reg = vs[-1]
        for t in range(c2c.CAL_BEATS):
            v_in, vs, vo = c2c.one_beat(net, X[:, t], v_in, vs, vo, reg)
            reg = vs[-1]
            if t >= c2c.CAL_FROM:
                for k, v in enumerate(vs):
                    acc[k].append(v)
    return [torch.stack(a).mean((0, 1)) for a in acc]


def gains(net):
    """Gate gain a layer: GAIN_K times the root of the number of sources its cells have in use."""
    return GAIN_K * math.sqrt(net.NC), GAIN_K * math.sqrt(N_IN + net.widths[1])


def lively(net, seed):
    """CS2c's lively gates on both layers, starting values only: each cell's two gates become a matched pair centred
    on that cell's own mean voltage."""
    for _ in range(c2c.CAL_PASSES):
        m = levels(net, seed)
        with torch.no_grad():
            for k, A in enumerate(gains(net)):
                n, mk = net.widths[k], m[k].double()
                net.gate_a[k + 1][:n], net.gate_b[k + 1][:n] = A, -A * mk
                net.gate_a[k + 1][n:], net.gate_b[k + 1][n:] = -A, A * mk
    return net


@functools.lru_cache(maxsize=None)
def loop_width():
    target = cs.make(TASK, "LF", 1).trainable()
    return min(range(64, 241), key=lambda n: abs(bare(1, n).trainable() - target))


def make(task, arm, seed):
    assert task == TASK
    return lively(bare(seed, loop_width()), seed) if arm == "F1" else c2c.make(TASK, "LPv", seed)


def input_signals(net, B=64, T=12, seed=5):
    """The input cells' signed signal (rising gate minus falling gate) at the end of each beat, and the symbol then."""
    rng = np.random.default_rng([seed, 79])
    Xn = cs.streams(TASK, B, T, rng)[0]
    X = torch.from_numpy(Xn)
    sig = []
    with torch.no_grad():
        v_in, vs, vo = c2c._rest(net, B)
        reg = vs[-1]
        for t in range(T):
            v_in, vs, vo = c2c.one_beat(net, X[:, t], v_in, vs, vo, reg)
            reg = vs[-1]
            r, f = net._gates(1, vs[0])
            sig.append(r - f)
    return torch.stack(sig, 1), Xn.argmax(-1)


# ------------------------------------------------------------------------------------ runs
def run(arm, seed, updates):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    start = c2c.loop_radius(make(TASK, arm, seed), TASK)
    net, log, seconds = c2.train_copy(TASK, arm, seed, updates, maker=make)
    res = dict(task=TASK, arm=arm, seed=seed, updates=updates, trainable=net.trainable(), widths=list(net.widths),
               start=start, end=c2c.loop_radius(net, TASK), bands=cs.bench(net, TASK),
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
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_state2f.py"), "run", "--arm", a, "--seed", str(s),
                   "--updates", str(u)]
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log,
                         (a, s, u)))
        time.sleep(5)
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
    lines = ["CS2f (circuit_state2f.py; pass_marks_cs2f_our_cell.txt): does the cells-only build learn the cups game in "
             "our own cell?",
             f"Per cent of beats with the right state, by band of beats, on {cs.B_TEST} fresh streams of {cs.T_TEST} "
             f"beats (bench seed {cs.BENCH_SEED}); CS1's cups game and practice.",
             "'start', 'end': how much of what the loop holds survives one beat (spectral radius), before and after "
             "practice. 'cut': the loop cut, beats 129-256.",
             f"'long': {cs.B_TEST} fresh streams of {c2b.LONG_T} beats, per cent right on beats "
             f"{c2b.LONG_T // 2 + 1}-{c2b.LONG_T}; 'whole': streams right on every beat.",
             "",
             "arm seed updates trainable  start    end   1-32  33-64 65-128 129-256     cut    loss <0.05 at    long whole "
             "s/update  what"]
    for key in PLAN:
        if key not in res:
            continue
        r = res[key]
        a, s, u = key
        b = r["bands"]
        fu = c2.first_under(r["log"])
        lines.append(f"{a:3s} {s:4d} {u:7d} {r['trainable']:9,d} {r['start']['radius']:6.3f} {r['end']['radius']:6.3f} "
                     f"{b['1-32']:6.2f} {b['33-64']:6.2f} {b['65-128']:6.2f} {b[FAR]:7.2f} {r['bands_cut'][FAR]:7.2f} "
                     f"{r['log'][-1]['loss']:7.4f} {(str(fu) if fu else '-'):>8s} {r['long']['late_pct']:7.2f} "
                     f"{r['long']['perfect_streams']:5d} {r['seconds'] / u:8.3f}  {NAMES[a]}")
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


# ------------------------------------------------------------------------------------ selftest
def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    rng = np.random.default_rng(5)
    target = cs.make(TASK, "LF", 1).trainable()
    net = make(TASK, "F1", 1)
    n, NC = loop_width(), net.NC
    say("1. F1's trainable count within 1% of LF's", abs(net.trainable() / target - 1.0) < 0.01,
        f"F1 {net.trainable():,} with {N_IN} input cells and {n} looped cells; LF {target:,}")
    with torch.no_grad():
        WA, WC, WO = (layer.physical()[0] for layer in (net.layers[0], net.layers[1], net.Lout))
    dA, dC = net.layers[0].d_in, net.layers[1].d_in
    off = (float(WA[:, NC:dA].abs().sum() + WA[:, dA + NC:].abs().sum()),
           float(WC[:, :NC].abs().sum() + WC[:, dC:dC + NC].abs().sum()),
           float(WO[:, :NC + N_IN].abs().sum() + WO[:, dC:dC + NC + N_IN].abs().sum()))
    on = (float(WA[:, :NC].sum()), float(WC[:, NC:NC + N_IN].sum()), float(WC[:, NC + N_IN:dC].sum()),
          float(WO[:, NC + N_IN:dC].sum()))
    say("2. the three sets of links are off (conductance exactly 0) and the links in use are on", off == (0.0, 0.0, 0.0)
        and min(on) > 0.0, f"off {off}; lanes->input {on[0]:.1f}, input->loop {on[1]:.1f}, loop->loop {on[2]:.1f}, "
                             f"loop->output {on[3]:.2f}")
    X = torch.from_numpy(cs.streams(TASK, 8, 12, rng)[0])
    with torch.no_grad():
        v_in, vs, vo = c2c._rest(net, 8)
        a1 = c2c.one_beat(net, X[:, 0], v_in, vs, vo, vs[-1])
        a2 = c2c.one_beat(net, X[:, 0], v_in, vs, vo, torch.rand_like(vs[-1]))
        z = net(X)
        causal = torch.allclose(z[:, :6], net(X[:, :6]), atol=1e-5)
        net.cut = True
        zc = net(X)
        net.cut = False
    say("3. the input cells do not feel the register; the looped cells do; answers depend on earlier beats only; "
        "cutting the loop changes them", torch.equal(a1[1][0], a2[1][0]) and not torch.allclose(a1[1][1], a2[1][1])
        and causal and (z - zc).abs().max().item() > 1e-4)
    sig, sym = input_signals(net)
    per = torch.stack([sig[torch.from_numpy(sym == k)].mean(0) for k in range(NC)])     # (symbols, input cells)
    say("4. F1's input cells give sharp signals that differ from symbol to symbol", sig.abs().mean().item() > 0.3
        and per.std(0).mean().item() > 0.15, f"mean size {sig.abs().mean().item():.2f}; spread across the five symbols "
                                               f"{per.std(0).mean().item():.2f}")
    rad = [c2c.loop_radius(make(TASK, "F1", s), TASK)["radius"] for s in SEEDS]
    gi, gl = gains(net)
    say("5. F1's starting loop strength lies between 0.4 and 1.3 on seeds 1-3", all(0.4 < r < 1.3 for r in rad),
        f"{rad}; gate gains {gi:.0f} a volt (input cells) and {gl:.0f} a volt (looped cells)")
    Xb, yb, _ = cs.streams(TASK, 16, 16, rng)
    net2 = make(TASK, "F1", 2)
    loss = F.cross_entropy(net2(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
    loss.backward()
    gA = net2.layers[0].w_up.grad
    say("6. one update is finite, reaches the input cells' lane links and leaves the switched-off links alone",
        all(p.grad is None or torch.isfinite(p.grad).all() for p in net2.parameters())
        and gA[:, :NC].abs().sum().item() > 0 and gA[:, NC:dA].abs().sum().item() == 0.0, f"loss {loss.item():.4f}")
    f0, lp = make(TASK, "F0", 1), c2c.make(TASK, "LPv", 1)
    with torch.no_grad():
        same = torch.equal(f0(X), lp(X))
    say("7. F0 is CS2c's LPv value for value; it is the same every time it is made; so is F1", same
        and torch.equal(make(TASK, "F1", 1)(X).detach(), z), f"F0 widths {list(f0.widths)}")
    say("8. 9 planned runs, none twice", len(PLAN) == 9 and len(set(PLAN)) == 9)
    torch.set_num_threads(1)
    for arm in ("F1", "F0"):
        net = make(TASK, arm, 1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-9)
        t0 = time.perf_counter()
        for _ in range(3):
            Xb, yb, _ = cs.streams(TASK, cs.B_TRAIN, cs.T_TRAIN, rng)
            loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        dt = (time.perf_counter() - t0) / 3
        print(f"  timing {arm}: {dt:.3f} s an update on one thread ({dt * SHORT / 60:.0f} min for {SHORT}, "
              f"{dt * LONG / 60:.0f} min for {LONG})", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--arm", choices=("F1", "F0"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=SHORT)
    ap.add_argument("--jobs", type=int, default=9)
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
