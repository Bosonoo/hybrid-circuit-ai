"""CS2h: is it the tie or the sharpness, and does the tied link keep the loop's other jobs? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs2h_tie_or_sharpness.txt (4:54 am Sydney time).

CS2g's K3 differs from its K12 in two things: tied links, and one learned sharpness a cell. Here, on the cups game:
  T1   free links, one sharpness (K12's start and links; K3's gates)
  T2   tied links, sharpness held (K3 with its sharpness not trained)
and K3 itself, built by the same rule for other tasks: CS1's LATEST, TOGGLE and COUNT3, and CS3's planner task.
All arms are CS2f's F1 build run by CS1's own forward pass. Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u circuit_state2h.py check
  python -I -B -u circuit_state2h.py run --arm T1|T2|K3 --task SHELL|LATEST|TOGGLE|COUNT3|PLAN --seed 1
  python -I -B -u circuit_state2h.py all [--jobs 18]
  python -I -B -u circuit_state2h.py digest
"""
import argparse
import functools
import json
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
import circuit_state2c as c2c  # noqa: E402
import circuit_state2f as c2f  # noqa: E402
import circuit_state2g as c2g  # noqa: E402
import circuit_plan as cp  # noqa: E402  (adds the planner task to CS1's tables, for this process only)

OUT = HERE / "results" / "circuit_state2h"
SEEDS, FAR, N_IN = cs.SEEDS, cs.FAR, c2f.N_IN
CUPS, OTHERS, PLAN = "SHELL", ("LATEST", "TOGGLE", "COUNT3"), cp.TASK
LONG, SHORT = 6000, 2000
RUNS = ([(a, CUPS, s) for a in ("T1", "T2") for s in SEEDS] + [("K3", t, s) for t in OTHERS for s in SEEDS]
        + [("K3", PLAN, s) for s in SEEDS])
NAMES = {"T1": "free links, one sharpness", "T2": "tied links, sharpness held", "K3": "CS2g's K3"}


# ------------------------------------------------------------------------------------ K3 for any task
def bare(task, seed, n):
    """circuit_state2f.bare for any task: one layer of 32 input cells under a loop layer of n, three sets of links
    switched off, fast input cells. For the cups it is that function's network value for value (selftest 1)."""
    net = c2b.WideLoop(task, seed, [N_IN], n)
    NC = net.NC
    A, C, O = net.layers[0], net.layers[1], net.Lout
    with torch.no_grad():
        d = A.d_in
        A.mask[:, NC:d] = 0.0
        A.mask[:, d + NC:] = 0.0
        d = C.d_in
        C.mask[:, :NC] = 0.0
        C.mask[:, d:d + NC] = 0.0
        d = O.d_in
        O.mask[:, :NC + N_IN] = 0.0
        O.mask[:, d:d + NC + N_IN] = 0.0
    cs._set_cap(A, 0.002, 0.006, torch.Generator().manual_seed(seed * 67 + 17))
    return net


def lanes(task, B, T, rng):
    return cp.plan_streams(B, T, rng, cp.P_NORMAL)[0] if task == PLAN else cs.streams(task, B, T, rng)[0]


def levels(net, task, seed):
    """circuit_state2f.levels for any task."""
    rng = np.random.default_rng([seed, 77, cs.TASKS.index(task)])
    X = torch.from_numpy(lanes(task, c2c.CAL_B, c2c.CAL_BEATS, rng))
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


def lively(net, task, seed):
    """circuit_state2f.lively for any task."""
    for _ in range(c2c.CAL_PASSES):
        m = levels(net, task, seed)
        with torch.no_grad():
            for k, A in enumerate(c2f.gains(net)):
                n, mk = net.widths[k], m[k].double()
                net.gate_a[k + 1][:n], net.gate_b[k + 1][:n] = A, -A * mk
                net.gate_a[k + 1][n:], net.gate_b[k + 1][n:] = -A, A * mk
    return net


@functools.lru_cache(maxsize=None)
def loop_width(task):
    target = (cp.make("LF", 1) if task == PLAN else cs.make(task, "LF", 1)).trainable()
    return min(range(64, 241), key=lambda n: abs(bare(task, 1, n).trainable() - target))


def centred(net):
    """Read the gates as CS2g's K3 does: a matched pair at each cell's present centre, one learned sharpness a cell."""
    net.__class__ = c2g.TiedNet
    net.kgain = c2f.gains(net)
    net.sharp = nn.ParameterList([nn.Parameter(torch.zeros(w, dtype=torch.float64)) for w in net.widths])
    with torch.no_grad():
        net.centre = [(-net.gate_b[k + 1][:w] / net.gate_a[k + 1][:w]).float() for k, w in enumerate(net.widths)]
    return c2g.fix_gates(net)


def k3(task, seed):
    """circuit_state2g.tied for any task."""
    net = centred(lively(c2g.signed_start(bare(task, seed, loop_width(task)), seed), task, seed))
    (C, a, b), (O, ao, bo) = c2g.spans(net)
    net.layers[1] = c2g.TiedLayer(C, a, b, *c2g.draws(seed, 0, C.width, b - a))
    net.Lout = c2g.TiedLayer(O, ao, bo, *c2g.draws(seed, 1, O.width, bo - ao))
    return net


def make(task, arm, seed):
    if arm == "K3":
        return k3(task, seed)
    assert task == CUPS
    if arm == "T1":                                          # K12's start and free links, K3's gates
        return centred(c2f.lively(c2g.signed_start(c2f.bare(seed, c2f.loop_width()), seed), seed))
    net = c2g.make(CUPS, "K3", seed)                         # T2: K3 with its sharpness held
    for p in net.sharp:
        p.requires_grad_(False)
    return net


def train(arm, task, seed, updates=None):
    if task != PLAN:
        return c2.train_copy(task, arm, seed, updates or (LONG if task == CUPS else SHORT), maker=make)
    keep = cp.make
    cp.make = lambda a, s: k3(PLAN, s)  # noqa: E731
    try:
        return cp.train(arm, seed, updates or cp.UPDATES)    # CS3's practice, with this network
    finally:
        cp.make = keep


# ------------------------------------------------------------------------------------ runs
def run(arm, task, seed):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    net, log, seconds = train(arm, task, seed)
    res = dict(task=task, arm=arm, seed=seed, updates=len(log) * 100, trained=c2g.trained_numbers(net),
               widths=list(net.widths), log=log, seconds=seconds)
    if task == PLAN:
        res.update(normal=cp.bench(net, "NORMAL"), slow=cp.bench(net, "SLOW"), normal_cut=cp.bench(net, "NORMAL", cut=True))
        tail = f"normal {res['normal']} slow {res['slow']}"
    else:
        res.update(start=c2c.loop_radius(make(task, arm, seed), task), end=c2c.loop_radius(net, task),
                   bands=cs.bench(net, task), bands_cut=cs.bench(net, task, cut=True))
        if task == CUPS:
            res["long"] = c2b.long_test(net, task)
        tail = f"bands {res['bands']} loop cut {res['bands_cut']}" + (f" long {res['long']}" if task == CUPS else "")
    (OUT / f"{arm}_{task}_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[{arm} {task} s{seed}] {tail}", flush=True)


def run_all(jobs):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo = [r for r in RUNS if not (OUT / f"{r[0]}_{r[1]}_s{r[2]}.json").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live, bad = [], 0
    while todo or live:
        while todo and len(live) < jobs:
            a, t, s = todo.pop(0)
            log = open(OUT / "logs" / f"{a}_{t}_s{s}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_state2h.py"), "run", "--arm", a, "--task", t,
                   "--seed", str(s)]
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log, (a, t, s)))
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
    for p in sorted(OUT.glob("*_s*.json")):
        r = json.loads(p.read_text())
        res[(r["arm"], r["task"], r["seed"])] = r
    lines = ["CS2h (circuit_state2h.py; pass_marks_cs2h_tie_or_sharpness.txt): is it the tie or the sharpness, and does the "
             "tied link keep the loop's other jobs?",
             f"CS1's tasks: per cent of beats with the right state, by band of beats, on {cs.B_TEST} fresh streams of "
             f"{cs.T_TEST} beats (bench seed {cs.BENCH_SEED}); 'cut': the loop cut, beats 129-256.",
             f"'long': {cs.B_TEST} fresh streams of {c2b.LONG_T} beats, per cent right on beats {c2b.LONG_T // 2 + 1}-"
             f"{c2b.LONG_T}; 'whole': streams right on every beat. 'trained': numbers that practice changes.",
             "",
             "task    arm seed updates trained cells  start    end   1-32  33-64 65-128 129-256     cut    loss <0.05 at    "
             "long whole s/update  what"]
    for a, t, s in RUNS:
        r = res.get((a, t, s))
        if r is None or t == PLAN:
            continue
        b = r["bands"]
        fu = c2.first_under(r["log"])
        lg = f"{r['long']['late_pct']:7.2f} {r['long']['perfect_streams']:5d}" if "long" in r else "      -     -"
        lines.append(f"{t:7s} {a:3s} {s:4d} {r['updates']:7d} {r['trained']:7,d} {r['widths'][1]:5d} "
                     f"{r['start']['radius']:6.3f} {r['end']['radius']:6.3f} {b['1-32']:6.2f} {b['33-64']:6.2f} "
                     f"{b['65-128']:6.2f} {b[FAR]:7.2f} {r['bands_cut'][FAR]:7.2f} {r['log'][-1]['loss']:7.4f} "
                     f"{(str(fu) if fu else '-'):>8s} {lg} {r['seconds'] / r['updates']:8.3f}  {NAMES[a]}")
    lines += ["", "The planner task (CS3's practice and tests). NORMAL: beats 129-256 and whole shapes; SLOW: all beats and "
                  "whole shapes; 'cut': NORMAL beats 129-256 with the loop cut.",
              "arm seed trained cells | NORMAL 129-256 shapes | SLOW    all shapes |    cut    loss <0.05 at s/update"]
    for s in SEEDS:
        r = res.get(("K3", PLAN, s))
        if r is None:
            continue
        n, sl = r["normal"], r["slow"]
        fu = c2.first_under(r["log"])
        lines.append(f"K3  {s:4d} {r['trained']:7,d} {r['widths'][1]:5d} | {n[FAR]:14.2f} {n['whole_shapes_pct']:6.2f} | "
                     f"{sl['all']:11.2f} {sl['whole_shapes_pct']:6.2f} | {r['normal_cut'][FAR]:6.2f} {r['log'][-1]['loss']:7.4f} "
                     f"{(str(fu) if fu else '-'):>8s} {r['seconds'] / r['updates']:8.3f}")
    word = lambda ok: "not all in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    far = lambda a, t: [res[(a, t, s)]["bands"][FAR] for s in SEEDS if (a, t, s) in res]  # noqa: E731
    full = lambda v: None if len(v) < len(SEEDS) else all(x >= 90.0 for x in v)  # noqa: E731
    lines += ["", "MARKS (each on every one of seeds 1-3; at least 90%)"]
    for m, a in (("A1", "T1"), ("A2", "T2")):
        v = far(a, CUPS)
        lines.append(f"  {m}  {a} ({NAMES[a]}) on the cups, beats 129-256 {v}: {word(full(v))} "
                     f"({sum(x >= 90.0 for x in v)} of {len(v)} seeds)")
    oks = []
    for t in OTHERS:
        v = far("K3", t)
        oks.append(full(v))
        lines.append(f"  KK  K3 on {t}, beats 129-256 {v}: {word(oks[-1])}")
    lines.append(f"  KK overall: {word(None if any(o is None for o in oks) else all(oks))}")
    pn = [res[("K3", PLAN, s)]["normal"][FAR] for s in SEEDS if ("K3", PLAN, s) in res]
    ps = [res[("K3", PLAN, s)]["slow"]["all"] for s in SEEDS if ("K3", PLAN, s) in res]
    lines.append(f"  KP  K3 on the planner task, NORMAL {pn} SLOW {ps}: "
                 f"{word(None if len(pn) < len(SEEDS) else all(x >= 90.0 for x in pn + ps))}")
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
    X = torch.from_numpy(cs.streams(CUPS, 8, 12, rng)[0])
    with torch.no_grad():
        zk3, zk12 = c2g.make(CUPS, "K3", 1)(X), c2g.make(CUPS, "K12", 1)(X)
        mine = make(CUPS, "K3", 1)(X)
        t1, t2 = make(CUPS, "T1", 1), make(CUPS, "T2", 1)
        z1, z2 = t1(X), t2(X)
    say("1. K3 built here for the cups is CS2g's K3 value for value", torch.equal(mine, zk3) and loop_width(CUPS)
        == c2f.loop_width())
    say("2. T1 starts with K12's answers; its links are four free conductances and its sharpness is trained",
        torch.allclose(z1, zk12, atol=2e-4) and not isinstance(t1.layers[1], c2g.TiedLayer)
        and t1.layers[1].w_up.requires_grad and t1.sharp[1].requires_grad and not t1.gate_a[2].requires_grad,
        f"largest difference {(z1 - zk12).abs().max().item():.1e}")
    say("3. T2 is K3 with its sharpness held", torch.equal(z2, zk3) and isinstance(t2.layers[1], c2g.TiedLayer)
        and not t2.sharp[1].requires_grad and t2.layers[1].pair.requires_grad)
    sizes, fine = {}, True
    for task in OTHERS + (PLAN,):
        net = k3(task, 1)
        K = cp.K if task == PLAN else cs.CLASSES[task]
        Xt = torch.from_numpy(lanes(task, 6, 14, rng))
        with torch.no_grad():
            z = net(Xt)
            causal = torch.allclose(z[:, :7], net(Xt[:, :7]), atol=1e-5)
            net.cut = True
            zc = net(Xt)
            net.cut = False
        fine &= z.shape == (6, 14, K) and causal and (z - zc).abs().max().item() > 1e-4
        sizes[task] = (net.widths[1], c2g.trained_numbers(net))
    say("4. K3 builds for LATEST, TOGGLE, COUNT3 and the planner task: right answers' shape, earlier beats only, the loop "
        "matters", fine, f"(looped cells, trained numbers) {sizes}")
    upd = True
    for arm, task in (("T1", CUPS), ("T2", CUPS), ("K3", "TOGGLE")):
        net = make(task, arm, 2)
        Xb, yb, _ = cs.streams(task, 16, 16, rng)
        loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, cs.CLASSES[task]), torch.from_numpy(yb).reshape(-1))
        loss.backward()
        upd &= all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        if arm == "T2":
            upd &= net.sharp[1].grad is None
    net, log, _ = train("K3", PLAN, 1, updates=1)
    say("5. one update is finite for T1, T2 and K3; T2's sharpness gets no learning signal; one update of CS3's practice "
        "runs with K3 and CS3's own maker is put back", upd and len(log) == 1 and np.isfinite(log[0]["loss"])
        and cp.make.__name__ == "make", f"planner loss after one update {log[0]['loss']}")
    say("6. 18 planned runs, none twice", len(RUNS) == 18 and len(set(RUNS)) == 18)
    torch.set_num_threads(1)
    for arm, task in (("K3", "TOGGLE"), ("K3", PLAN)):
        net = make(task, arm, 1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-9)
        K = cp.K if task == PLAN else cs.CLASSES[task]
        t0 = time.perf_counter()
        for _ in range(3):
            if task == PLAN:
                Xb, yb, _ = cp.plan_streams(cp.B_TRAIN, cp.T_TRAIN, rng, cp.P_NORMAL)
            else:
                Xb, yb, _ = cs.streams(task, cs.B_TRAIN, cs.T_TRAIN, rng)
            loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, K), torch.from_numpy(yb).reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        dt = (time.perf_counter() - t0) / 3
        print(f"  timing K3 on {task}: {dt:.3f} s an update on one thread ({dt * SHORT / 60:.0f} min for {SHORT})", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--arm", choices=("T1", "T2", "K3"))
    ap.add_argument("--task", choices=(CUPS,) + OTHERS + (PLAN,))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=18)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.arm, a.task, a.seed)
    elif a.cmd == "all":
        run_all(a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
