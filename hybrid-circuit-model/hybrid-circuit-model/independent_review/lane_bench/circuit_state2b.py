"""CS2b: was the inner loop too narrow for the cups game? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs2b_wide_loop.txt (2:32 am Sydney time).

CS1's loop circuit LF sends 16 cells round its loop and did not learn the cups game (SHELL). Two arms with the same
kind of loop made wide, in CS1's own cell and with CS1's own forward pass:
  LW   LF with a loop layer of 64 cells in place of 16; the four layers under it narrowed to hold the count
  LP   one layer, all of it in the loop: its sources are the lanes and every one of its own cells' voltages at the
       end of the beat before
The tasks, the streams, the practice and the test are CS1's own code. Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u circuit_state2b.py check
  python -I -B -u circuit_state2b.py run --task SHELL --arm LW|LP --seed 1
  python -I -B -u circuit_state2b.py all [--jobs 12]        every planned run that has no result file yet
  python -I -B -u circuit_state2b.py digest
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
import layered as ly  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "circuit_state2b"
ARMS = ("LW", "LP")
SEEDS = cs.SEEDS
UPDATES = cs.UPDATES
OTHERS = ("LATEST", "TOGGLE", "COUNT3")
RC_WIDE = 64
FAR = cs.FAR
LONG_T, LONG_SEED = 2048, 171


def plan():
    """The 24 registered runs, the cups first."""
    return ([("SHELL", a, s) for a in ARMS for s in SEEDS]
            + [(t, a, s) for a in ARMS for t in OTHERS for s in SEEDS])


class WideLoop(cs.StateCircuit):
    """CS1's loop circuit with its shape free: `under` lists the widths of the layers under the loop layer (it may be
    empty) and `rc` is the loop layer's width. Built by CS1's steps in CS1's order, and run by CS1's own forward pass,
    which this class inherits. With under = [48, 48, 48, 48] and rc = 16 it is LF value for value (selftest 1)."""

    def __init__(self, task, seed, under, rc):
        nn.Module.__init__(self)
        torch.manual_seed(seed)
        dev = torch.device("cpu")
        NC, K = cs.lanes_of(task), cs.CLASSES[task]
        self.NC, self.K, self.loop, self.cut, self.reg_override = NC, K, True, False, None
        self.rc = rc
        f64 = dict(dtype=torch.float64)
        self.in_gain = nn.Parameter(torch.zeros((), **f64))
        self.c_in = nn.Parameter(torch.full((NC,), -8.0, **f64))
        self.w_leak_in = nn.Parameter(torch.full((NC,), _logit(0.9), **f64))
        self.widths = list(under) + [rc]
        kw = dict(rise_only_first=NC, log_cap=True, cap_hi=2.0)
        self.layers = nn.ModuleList()
        self.gate_a, self.gate_b = nn.ParameterList(), nn.ParameterList()
        a, b = ly._init_node_gates(NC, 2, seed * 31 + 100, dev, identity=True)
        self.gate_a.append(nn.Parameter(a))
        self.gate_b.append(nn.Parameter(b))
        d = NC
        for k, w in enumerate(self.widths):
            self.layers.append(ly.ConductanceLayer(d + rc, w, 2, seed + 1 + k, dev, **kw))
            a, b = ly._init_node_gates(w, 2, seed * 31 + 101 + k, dev)
            self.gate_a.append(nn.Parameter(a))
            self.gate_b.append(nn.Parameter(b))
            d += w
        self.Lout = ly.ConductanceLayer(d, K, 2, seed + 9, dev, **kw)
        gen = torch.Generator().manual_seed(seed * 53 + 7)
        for layer in list(self.layers) + [self.Lout]:
            self._scale_init(layer, gen)
        cs._set_cap(self.layers[-1], 0.002, 0.006, gen)
        cs._set_cap(self.Lout, 0.002, 0.006, gen)
        self.beta = nn.Parameter(torch.tensor(8.0, **f64))


def _count(task, under, rc):
    return WideLoop(task, 1, under, rc).trainable()


@functools.lru_cache(maxsize=None)
def shape(task, arm):
    """(widths under the loop layer, the loop layer's width): the shape whose trainable count is nearest to LF's."""
    target = cs.make(task, "LF", 1).trainable()
    if arm == "LW":
        w = min(range(12, 49), key=lambda w: abs(_count(task, [w] * 4, RC_WIDE) - target))
        return (w,) * 4, RC_WIDE
    n = min(range(64, 241), key=lambda n: abs(_count(task, [], n) - target))
    return (), n


def make(task, arm, seed):
    under, rc = shape(task, arm)
    return WideLoop(task, seed, list(under), rc)


# ------------------------------------------------------------------------------------ the tests
def long_test(net, task, B=cs.B_TEST, T=LONG_T, seed=LONG_SEED, chunk=25):
    """200 fresh streams of 2,048 beats: per cent right on beats 1,025-2,048, and streams right on every beat."""
    rng = np.random.default_rng([seed, 99, cs.TASKS.index(task)])
    X, y, _ = cs.streams(task, B, T, rng)
    right = []
    with torch.no_grad():
        for i in range(0, B, chunk):
            right.append(net(torch.from_numpy(X[i:i + chunk])).argmax(-1) == torch.from_numpy(y[i:i + chunk]))
    right = torch.cat(right)
    return dict(streams=B, beats=T, late_pct=round(100.0 * right[:, T // 2:].float().mean().item(), 3),
                all_pct=round(100.0 * right.float().mean().item(), 3), perfect_streams=int(right.all(1).sum()))


def run(task, arm, seed):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    net, log, seconds = c2.train_copy(task, arm, seed, UPDATES, maker=make)
    under, rc = shape(task, arm)
    res = dict(task=task, arm=arm, seed=seed, updates=UPDATES, trainable=net.trainable(), under=list(under), loop=rc,
               bands=cs.bench(net, task), bands_cut=cs.bench(net, task, cut=True), log=log, seconds=seconds)
    if task == "SHELL":
        res["long"] = long_test(net, task)
    (OUT / f"{task}_{arm}_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[{task} {arm} s{seed}] bands {res['bands']} loop cut {res['bands_cut']}"
          + (f" long {res['long']}" if "long" in res else ""), flush=True)


def run_all(jobs):
    """Every planned run that has no result file yet, as separate one-thread processes, `jobs` at a time."""
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo = [r for r in plan() if not (OUT / f"{r[0]}_{r[1]}_s{r[2]}.json").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live, bad = [], 0
    while todo or live:
        while todo and len(live) < jobs:
            t, a, s = todo.pop(0)
            log = open(OUT / "logs" / f"{t}_{a}_s{s}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_state2b.py"), "run", "--task", t, "--arm", a,
                   "--seed", str(s)]
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log,
                         (t, a, s)))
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


# ------------------------------------------------------------------------------------ the digest and the marks
def digest():
    res = {}
    for p in sorted(OUT.glob("*_s*.json")):
        r = json.loads(p.read_text())
        res[(r["task"], r["arm"], r["seed"])] = r
    lines = ["CS2b (circuit_state2b.py; pass_marks_cs2b_wide_loop.txt): was the inner loop too narrow for the cups game?",
             f"Per cent of beats with the right state, by band of beats, on {cs.B_TEST} fresh streams of {cs.T_TEST} "
             f"beats (bench seed {cs.BENCH_SEED}).",
             f"Practice: {UPDATES} updates of {cs.B_TRAIN} streams of {cs.T_TRAIN} beats. 'cut': tested with the loop "
             "cut, beats 129-256. Loss: last 100 updates.",
             f"'long': {cs.B_TEST} fresh streams of {LONG_T} beats (seed {LONG_SEED}), per cent right on beats "
             f"{LONG_T // 2 + 1}-{LONG_T}; 'whole': streams right on every beat.",
             "",
             "task    arm seed trainable   shape           1-32  33-64 65-128 129-256     cut    loss <0.05 at    long "
             "whole s/update"]
    for key in plan():
        if key not in res:
            continue
        r = res[key]
        t, a, s = key
        b = r["bands"]
        fu = c2.first_under(r["log"])
        shp = ("4x" + str(r["under"][0]) + "+" if r["under"] else "") + str(r["loop"])
        lg = (f"{r['long']['late_pct']:7.2f} {r['long']['perfect_streams']:5d}" if "long" in r else "      -     -")
        lines.append(f"{t:7s} {a:3s} {s:4d} {r['trainable']:9,d}   {shp:12s} {b['1-32']:6.2f} {b['33-64']:6.2f} "
                     f"{b['65-128']:6.2f} {b[FAR]:7.2f} {r['bands_cut'][FAR]:7.2f} {r['log'][-1]['loss']:7.4f} "
                     f"{(str(fu) if fu else '-'):>8s} {lg} {r['seconds'] / r['updates']:8.3f}")
    far = lambda t, a: [res[(t, a, s)]["bands"][FAR] for s in SEEDS if (t, a, s) in res]  # noqa: E731

    def mark(t, a):
        v = far(t, a)
        return (None if len(v) < len(SEEDS) else all(x >= 90.0 for x in v)), v

    word = lambda ok: "not all seeds in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    lines += ["", "MARKS (each on every one of seeds 1-3; FAR is beats 129-256; pass is at least 90%)"]
    for arm, m, k in (("LW", "W", "KW"), ("LP", "Q", "KQ")):
        ok, v = mark("SHELL", arm)
        lines.append(f"  {m:2s}  SHELL   {arm} FAR {v}: {word(ok)}")
        oks = []
        for t in OTHERS:
            o, v = mark(t, arm)
            oks.append(o)
            lines.append(f"  {k:2s}  {t:7s} {arm} FAR {v}: {word(o)}")
        lines.append(f"  {k} overall: {word(None if any(o is None for o in oks) else all(oks))}")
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
    t = "SHELL"
    X = torch.from_numpy(cs.streams(t, 8, 12, rng)[0])
    # 1. at LF's shape the new class is CS1's LF value for value
    old, new = cs.make(t, "LF", 3), WideLoop(t, 3, [cs.W] * 4, cs.RC)
    po, pn = dict(old.named_parameters()), dict(new.named_parameters())
    same_p = po.keys() == pn.keys() and all(torch.equal(po[k], pn[k]) for k in po)
    with torch.no_grad():
        gap = (old(X) - new(X)).abs().max().item()
    say("1. at LF's shape the new class is CS1's LF: same starting values, same outputs", same_p and gap == 0.0,
        f"largest gap {gap:.1e}")
    # 2. shapes and sizes
    for task in cs.TASKS:
        n = {"G": cs.make(task, "G", 1).trainable(), "LF": cs.make(task, "LF", 1).trainable()}
        note = []
        for arm in ARMS:
            under, rc = shape(task, arm)
            n[arm] = make(task, arm, 1).trainable()
            note.append(f"{arm} {n[arm]:,} ({'4 x ' + str(under[0]) + ' under ' if under else 'one layer of '}{rc})")
        spread = max(n.values()) / min(n.values()) - 1.0
        say(f"2. {task}: trainable counts within 10%", spread <= 0.10,
            f"G {n['G']:,}, LF {n['LF']:,}, " + ", ".join(note))
    # 3. the loop is read, and cut it is not
    for arm in ARMS:
        net = make(t, arm, 3)
        with torch.no_grad():
            base = net(X)
            net.reg_override = torch.rand(8, 12, net.rc)
            moved = (net(X) - base).abs().max().item()
            net.cut = True
            c1 = net(X)
            net.reg_override = torch.rand(8, 12, net.rc)
            moved_cut = (net(X) - c1).abs().max().item()
            net.cut, net.reg_override = False, None
        say(f"3. {arm}: filling the register with noise moves the output; with the loop cut it does not",
            moved > 1e-6 and moved_cut == 0.0, f"moved {moved:.1e}, cut {moved_cut:.1e}")
    # 4. one update of each arm: finite, and the gradient reaches the loop's links
    for arm in ARMS:
        net = make(t, arm, 2)
        Xb, yb, _ = cs.streams(t, 16, 16, rng)
        loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
        loss.backward()
        fin = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        g = 0.0
        for layer in net.layers:
            d_in = layer.d_in
            g += layer.w_up.grad[:, d_in - net.rc:d_in].abs().sum().item()
        say(f"4. {arm}: one update is finite and reaches the loop's links", fin and g > 0,
            f"loss {loss.item():.4f}; gradient on the loop's links {g:.2e}")
    # 5. the long test's streams, drawn a second way (the order of draws in ChatGPT's switches.py)
    r1 = np.random.default_rng([LONG_SEED, 99, cs.TASKS.index(t)])
    _, y1, sym = cs.streams(t, 6, 64, r1)
    r2 = np.random.default_rng([LONG_SEED, 99, 3])
    act = r2.random((6, 64)) < .5
    ev = np.where(act, r2.integers(3, size=(6, 64)), r2.integers(2, size=(6, 64)) + 3)
    table = np.array([[1, 0, 2], [0, 2, 1], [2, 1, 0], [0, 1, 2], [0, 1, 2]])
    st, y2 = np.zeros(6, dtype=np.int64), np.zeros((6, 64), dtype=np.int64)
    for i in range(64):
        st = table[ev[:, i], st]
        y2[:, i] = st
    say("5. the long test's streams and answers equal a second, independent drawing", (ev == sym).all()
        and (y1 == y2).all())
    # 6. the plan and the copied practice loop
    say("6. 24 planned runs, none twice", len(plan()) == 24 and len(set(plan())) == 24)
    # 7. timing (scores nothing)
    torch.set_num_threads(1)
    for arm in ARMS:
        net = make(t, arm, 1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-9)
        t0 = time.perf_counter()
        for _ in range(2):
            Xb, yb, _ = cs.streams(t, cs.B_TRAIN, cs.T_TRAIN, rng)
            loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        dt = (time.perf_counter() - t0) / 2
        t0 = time.perf_counter()
        lt = long_test(net, t, B=25)
        print(f"  timing {arm}: {dt:.2f} s an update on one thread ({dt * UPDATES / 60:.0f} min for {UPDATES}); the "
              f"long test would take {(time.perf_counter() - t0) * 8:.0f} s (untrained: {lt['late_pct']}% right)",
              flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--task", choices=cs.TASKS)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.task, a.arm, a.seed)
    elif a.cmd == "all":
        run_all(a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
