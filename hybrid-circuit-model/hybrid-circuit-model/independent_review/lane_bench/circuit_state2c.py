"""CS2c: does a lively start to the loop cure the cups game? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs2c_lively_loop.txt (2:53 am Sydney time).

On untrained networks, a difference in what our loop holds shrinks to 1 to 5% in one beat; in the looped layer of
ChatGPT's SX test 95% survives. The three arms here are CS1's LF and CS2b's LW and LP with a lively start. Only
starting values change:
  1. every layer's lane links start by layered.py's fan-in rule, as if a lane were one more cell
  2. the loop layer's two gates a cell start as a matched pair centred on the cell's own resting voltage, with a gain
     of 30.4 times the square root of the loop layer's number of sources
The tasks, the streams, the practice and the test are CS1's own code. Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u circuit_state2c.py check
  python -I -B -u circuit_state2c.py measure               the loop's starting strength, every arm, no training
  python -I -B -u circuit_state2c.py run --task SHELL --arm LFv|LWv|LPv --seed 1
  python -I -B -u circuit_state2c.py all [--jobs 16]
  python -I -B -u circuit_state2c.py digest
"""
import argparse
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
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "circuit_state2c"
ARMS = ("LFv", "LWv", "LPv")
PLAIN = {"LFv": "LF", "LWv": "LW", "LPv": "LP"}
SEEDS = cs.SEEDS
UPDATES = cs.UPDATES
OTHERS = ("LATEST", "TOGGLE", "COUNT3")
FAR = cs.FAR
GAIN_K = 30.4                                              # gate gain = GAIN_K * sqrt(sources of the loop layer)
CAL_B, CAL_BEATS, CAL_FROM, CAL_PASSES = 64, 12, 4, 3


def plan():
    """The 36 registered runs, the cups first."""
    return ([("SHELL", a, s) for a in ARMS for s in SEEDS]
            + [(t, a, s) for a in ARMS for t in OTHERS for s in SEEDS])


# ------------------------------------------------------------------------------------ one beat, and the loop's strength
def one_beat(net, X_t, v_in, vs, vo, reg):
    """circuit_state.StateCircuit.forward's body for one beat, the same arithmetic (selftest 1). Returns the new
    lane followers, cell voltages and output voltages; the register for the next beat is the last layer's."""
    P = [layer.physical() for layer in net.layers]
    Pout = net.Lout.physical()
    C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(net.c_in.float())
    g_in = torch.sigmoid(net.w_leak_in.float())
    a_in = torch.exp(-g_in * (cs.DT_SUB / C_in))
    b_in = (1.0 - a_in) / g_in.clamp_min(1e-12)
    k_in = (cs.K_MAX * torch.sigmoid(net.in_gain)).float()
    top, zeros = len(net.widths), torch.zeros(X_t.shape[0], net.NC)
    I = X_t.float() * k_in
    rr, rf = net._gates(top, reg)
    vs = list(vs)
    for _ in range(cs.S_SUB):
        v_new = a_in * v_in + b_in * I
        r, f = [net._gates(0, 0.5 * (v_in + v_new))[0]], [zeros]
        v_in = v_new
        for k, layer in enumerate(net.layers):
            a, b = cs._coeffs(P[k], layer.width, torch.cat(r + [rr] + f + [rf], -1))
            v_new = a * vs[k] + b
            rk, fk = net._gates(k + 1, 0.5 * (vs[k] + v_new))
            r.append(rk)
            f.append(fk)
            vs[k] = v_new
        a, b = cs._coeffs(Pout, net.K, torch.cat(r + f, -1))
        vo = a * vo + b
    return v_in, vs, vo


def _rest(net, B):
    return torch.zeros(B, net.NC), [torch.full((B, w), 0.5) for w in net.widths], torch.full((B, net.K), 0.5)


def rest_levels(net, task, seed):
    """Each loop cell's mean voltage at the end of beats 5 to 12 on 64 random streams. No answers are used."""
    rng = np.random.default_rng([seed, 77, cs.TASKS.index(task)])
    X = torch.from_numpy(cs.streams(task, CAL_B, CAL_BEATS, rng)[0])
    regs = []
    with torch.no_grad():
        v_in, vs, vo = _rest(net, CAL_B)
        reg = vs[-1]
        for t in range(CAL_BEATS):
            v_in, vs, vo = one_beat(net, X[:, t], v_in, vs, vo, reg)
            reg = vs[-1]
            if t >= CAL_FROM:
                regs.append(reg)
    return torch.stack(regs).mean((0, 1))


def lively(net, task, seed):
    """The lively start: starting values only (pass marks, THE ARMS)."""
    gen = torch.Generator().manual_seed(seed * 61 + 13)
    NC, top, n = net.NC, len(net.widths), net.widths[-1]
    with torch.no_grad():
        for layer in net.layers:                             # 1. the lanes start as gently as any other source
            w = _logit(min(max(1.0 / (0.3 * 2 * layer.d_in), 1e-5), 0.5))
            layer.w_up[:, :NC] = w + 0.5 * torch.randn(layer.width, NC, generator=gen)
            layer.w_dn[:, :NC] = w + 0.5 * torch.randn(layer.width, NC, generator=gen)
    A = GAIN_K * math.sqrt(net.layers[-1].d_in)
    for _ in range(CAL_PASSES):                              # 2. the loop layer's gates: a matched, centred pair
        m = rest_levels(net, task, seed).double()
        with torch.no_grad():
            net.gate_a[top][:n], net.gate_b[top][:n] = A, -A * m
            net.gate_a[top][n:], net.gate_b[top][n:] = -A, A * m
    return net


def loop_radius(net, task, B=16, warm=12, seed=0):
    """How much of what the loop holds survives one beat: the spectral radius of d(register after the beat) /
    d(register before it), the mean over B states reached after `warm` beats of random streams. Also the mean
    stretch (mean singular value) and how far a loop cell's voltage varies across streams."""
    rng = np.random.default_rng([seed, 78, cs.TASKS.index(task)])
    X = torch.from_numpy(cs.streams(task, B, warm + 1, rng)[0])
    with torch.no_grad():
        v_in, vs, vo = _rest(net, B)
        reg = vs[-1]
        for t in range(warm):
            v_in, vs, vo = one_beat(net, X[:, t], v_in, vs, vo, reg)
            reg = vs[-1]
    rad, stretch = [], []
    for b in range(B):
        def f(r):
            return one_beat(net, X[b:b + 1, warm], v_in[b:b + 1], [v[b:b + 1] for v in vs], vo[b:b + 1], r[None])[1][-1][0]
        J = torch.autograd.functional.jacobian(f, reg[b].clone())
        rad.append(torch.linalg.eigvals(J).abs().max().item())
        stretch.append(torch.linalg.svdvals(J).mean().item())
    return dict(radius=round(float(np.mean(rad)), 4), mean_stretch=round(float(np.mean(stretch)), 4),
                spread_V=round(reg.std(0).mean().item(), 5))


def chatgpt_layer_radius(seed, width=154, source=32, B=16, warm=12):
    """The same number for the looped layer of ChatGPT's SX test (arm D) at its starting values, rebuilt here from
    shared_board/chatgpt/round2/switches.py and pulse.py on branch chatgpt-v1 as read on 15 December. Its voltages
    are x = 2V - 1; a ratio of voltage changes does not depend on that. Nothing of its code is run."""
    torch.manual_seed(seed * 7 + 3)
    m = source + width
    receive = nn.Linear(5, source)
    logit_g, pair, rest = torch.randn(width, m) * .45, torch.randn(2, width, m) * .8, torch.randn(2, width) * .1
    g = logit_g.sigmoid() / m
    w = (g[None] * pair.tanh()).flatten(0, 1)
    bias = (g.sum(-1)[None] + rest.sigmoid() / math.sqrt(m)).flatten()
    speed = torch.linspace(-.05, 1.7, width).exp()
    slope = 3.8 * math.sqrt(m)

    def step(x, v):
        high, low = F.linear(torch.cat((x, (v * slope).tanh()), -1), w, bias).chunk(2, -1)
        hold = torch.exp(-(high + low) * speed)
        return hold * v + (1 - hold) * ((high - low) / (high + low))

    rng = np.random.default_rng([0, 78, cs.TASKS.index("SHELL")])
    X = torch.from_numpy(cs.streams("SHELL", B, warm + 1, rng)[0])
    with torch.no_grad():
        cur = receive(X).tanh()
        v = torch.zeros(B, width)
        for t in range(warm):
            v = step(cur[:, t], v)
    rad = []
    for b in range(B):
        J = torch.autograd.functional.jacobian(lambda u: step(cur[b, warm], u), v[b].clone())
        rad.append(torch.linalg.eigvals(J).abs().max().item())
    return float(np.mean(rad)), 4.0 * slope


def plain(task, arm, seed):
    p = PLAIN[arm]
    return cs.make(task, "LF", seed) if p == "LF" else c2b.make(task, p, seed)


def make(task, arm, seed):
    return lively(plain(task, arm, seed), task, seed)


def measure():
    """The loop's starting strength for every arm, plain and lively, on untrained networks."""
    lines = ["How much of what the loop holds survives one beat, on untrained networks (circuit_state2c.py measure).",
             "radius: spectral radius of d(register after a beat)/d(register before it); mean of 16 states a seed.",
             "", "task    arm  seed  plain radius  lively radius  lively mean stretch  lively spread V  gate gain"]
    for t in cs.TASKS:
        for a in ARMS:
            for s in SEEDS:
                p0 = loop_radius(plain(t, a, s), t)
                net = make(t, a, s)
                p1 = loop_radius(net, t)
                lines.append(f"{t:7s} {a:4s} {s:4d} {p0['radius']:13.4f} {p1['radius']:14.4f} {p1['mean_stretch']:20.4f} "
                             f"{p1['spread_V']:16.5f} {GAIN_K * math.sqrt(net.layers[-1].d_in):10.0f}")
                print(lines[-1], flush=True)
    r = [chatgpt_layer_radius(s) for s in SEEDS]
    lines += ["", f"ChatGPT's looped layer of 154 cells at its starting values, rebuilt from its code (seeds 1-3): "
                  f"{', '.join(f'{x[0]:.4f}' for x in r)}; its signal tanh({r[0][1] / 4:.1f} x) is a gate of gain "
                  f"{r[0][1]:.0f} a volt in our units."]
    print(lines[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "start_strength.txt").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------ runs
def run(task, arm, seed):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    start = loop_radius(make(task, arm, seed), task)
    net, log, seconds = c2.train_copy(task, arm, seed, UPDATES, maker=make)
    res = dict(task=task, arm=arm, seed=seed, updates=UPDATES, trainable=net.trainable(), widths=list(net.widths),
               start=start, end=loop_radius(net, task), bands=cs.bench(net, task),
               bands_cut=cs.bench(net, task, cut=True), log=log, seconds=seconds)
    if task == "SHELL":
        res["long"] = c2b.long_test(net, task)
    (OUT / f"{task}_{arm}_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[{task} {arm} s{seed}] start {start} bands {res['bands']} loop cut {res['bands_cut']}"
          + (f" long {res['long']}" if "long" in res else ""), flush=True)


def run_all(jobs):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo = [r for r in plan() if not (OUT / f"{r[0]}_{r[1]}_s{r[2]}.json").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live, bad = [], 0
    while todo or live:
        while todo and len(live) < jobs:
            t, a, s = todo.pop(0)
            log = open(OUT / "logs" / f"{t}_{a}_s{s}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_state2c.py"), "run", "--task", t, "--arm", a,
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
    lines = ["CS2c (circuit_state2c.py; pass_marks_cs2c_lively_loop.txt): does a lively start to the loop cure the cups "
             "game?",
             f"Per cent of beats with the right state, by band of beats, on {cs.B_TEST} fresh streams of {cs.T_TEST} "
             f"beats (bench seed {cs.BENCH_SEED}).",
             f"Practice: {UPDATES} updates of {cs.B_TRAIN} streams of {cs.T_TRAIN} beats. 'cut': tested with the loop "
             "cut, beats 129-256. Loss: last 100 updates.",
             "'start', 'end': how much of what the loop holds survives one beat (spectral radius), before and after "
             "practice.",
             f"'long': {cs.B_TEST} fresh streams of {c2b.LONG_T} beats, per cent right on beats "
             f"{c2b.LONG_T // 2 + 1}-{c2b.LONG_T}; 'whole': streams right on every beat.",
             "",
             "task    arm  seed trainable  start    end   1-32  33-64 65-128 129-256     cut    loss <0.05 at    long "
             "whole s/update"]
    for key in plan():
        if key not in res:
            continue
        r = res[key]
        t, a, s = key
        b = r["bands"]
        fu = c2.first_under(r["log"])
        lg = (f"{r['long']['late_pct']:7.2f} {r['long']['perfect_streams']:5d}" if "long" in r else "      -     -")
        lines.append(f"{t:7s} {a:4s} {s:4d} {r['trainable']:9,d} {r['start']['radius']:6.3f} {r['end']['radius']:6.3f} "
                     f"{b['1-32']:6.2f} {b['33-64']:6.2f} {b['65-128']:6.2f} {b[FAR]:7.2f} {r['bands_cut'][FAR]:7.2f} "
                     f"{r['log'][-1]['loss']:7.4f} {(str(fu) if fu else '-'):>8s} {lg} {r['seconds'] / r['updates']:8.3f}")
    far = lambda t, a: [res[(t, a, s)]["bands"][FAR] for s in SEEDS if (t, a, s) in res]  # noqa: E731

    def mark(t, a):
        v = far(t, a)
        return (None if len(v) < len(SEEDS) else all(x >= 90.0 for x in v)), v

    word = lambda ok: "not all seeds in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    lines += ["", "MARKS (each on every one of seeds 1-3; FAR is beats 129-256; pass is at least 90%)"]
    for arm, m, k in (("LPv", "VP", "KP"), ("LWv", "VW", "KW"), ("LFv", "VF", "KF")):
        ok, v = mark("SHELL", arm)
        lines.append(f"  {m}  SHELL   {arm} FAR {v}: {word(ok)}")
        oks = []
        for t in OTHERS:
            o, v = mark(t, arm)
            oks.append(o)
            lines.append(f"  {k}  {t:7s} {arm} FAR {v}: {word(o)}")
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
    # 1. one_beat, beat after beat, is the forward pass
    for arm in ARMS:
        for net in (plain(t, arm, 3), make(t, arm, 3)):
            with torch.no_grad():
                v_in, vs, vo = _rest(net, 8)
                reg, outs = vs[-1], []
                for i in range(12):
                    v_in, vs, vo = one_beat(net, X[:, i], v_in, vs, vo, reg)
                    reg = vs[-1]
                    outs.append(net.beta.float() * vo)
                gap = (torch.stack(outs, 1) - net(X)).abs().max().item()
            say(f"1. {arm}: one_beat, beat after beat, equals the forward pass", gap == 0.0, f"largest gap {gap:.1e}")
    # 2. the lively start changes starting values only
    for arm in ARMS:
        a, b = plain(t, arm, 3), make(t, arm, 3)
        pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
        changed = sorted(k for k in pa if not torch.equal(pa[k], pb[k]))
        top = len(a.widths)
        allowed = {f"gate_a.{top}", f"gate_b.{top}"} | {f"layers.{i}.w_{d}" for i in range(top) for d in ("up", "dn")}
        say(f"2. {arm}: same parts and count; only lane links and the loop layer's gates start differently",
            pa.keys() == pb.keys() and a.trainable() == b.trainable() and set(changed) <= allowed
            and f"gate_a.{top}" in changed, f"{len(changed)} tensors differ")
    # 3. the loop's starting strength, plain and lively, and ChatGPT's layer rebuilt
    for arm in ARMS:
        p0, p1 = loop_radius(plain(t, arm, 1), t), loop_radius(make(t, arm, 1), t)
        say(f"3. {arm} seed 1: the lively start raises what survives a beat to between 0.4 and 1.2",
            p0["radius"] < 0.1 and 0.4 < p1["radius"] < 1.2,
            f"plain {p0['radius']}, lively {p1['radius']} (mean stretch {p1['mean_stretch']}, spread "
            f"{p1['spread_V']} V)")
    r, gain = chatgpt_layer_radius(1)
    say("3. ChatGPT's looped layer, rebuilt at its starting values, seed 1", 0.8 < r < 1.1,
        f"{r:.3f}; gate gain {gain:.0f} a volt in our units")
    # 4. the loop is read, and cut it is not
    for arm in ARMS:
        net = make(t, arm, 3)
        with torch.no_grad():
            base = net(X)
            net.reg_override = torch.rand(8, 12, net.widths[-1])
            moved = (net(X) - base).abs().max().item()
            net.cut = True
            c1 = net(X)
            net.reg_override = torch.rand(8, 12, net.widths[-1])
            moved_cut = (net(X) - c1).abs().max().item()
            net.cut, net.reg_override = False, None
        say(f"4. {arm}: noise in the register moves the output; with the loop cut it does not",
            moved > 1e-6 and moved_cut == 0.0, f"moved {moved:.1e}, cut {moved_cut:.1e}")
    # 5. one update: finite, and the gradient reaches the loop's links and its gates
    for arm in ARMS:
        net = make(t, arm, 2)
        Xb, yb, _ = cs.streams(t, 16, 16, rng)
        loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
        loss.backward()
        fin = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        top, n = len(net.widths), net.widths[-1]
        g_links = sum(layer.w_up.grad[:, layer.d_in - n:layer.d_in].abs().sum().item() for layer in net.layers)
        g_gate = net.gate_a[top].grad.abs().sum().item()
        say(f"5. {arm}: one update is finite and reaches the loop's links and gates", fin and g_links > 0
            and g_gate > 0, f"loss {loss.item():.4f}; gradient on links {g_links:.2e}, on gate gains {g_gate:.2e}")
    # 6. the same start every time
    a, b = make(t, "LPv", 2), make(t, "LPv", 2)
    say("6. the lively start is the same every time it is made",
        all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters())))
    say("7. 36 planned runs, none twice", len(plan()) == 36 and len(set(plan())) == 36)
    # 8. timing (scores nothing)
    torch.set_num_threads(1)
    for arm in ARMS:
        t0 = time.perf_counter()
        net = make(t, arm, 1)
        loop_radius(net, t)
        t_make = time.perf_counter() - t0
        opt = torch.optim.Adam(net.parameters(), lr=1e-9)
        t0 = time.perf_counter()
        for _ in range(2):
            Xb, yb, _ = cs.streams(t, cs.B_TRAIN, cs.T_TRAIN, rng)
            loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        dt = (time.perf_counter() - t0) / 2
        print(f"  timing {arm}: {dt:.2f} s an update on one thread ({dt * UPDATES / 60:.0f} min for {UPDATES}); "
              f"making and measuring the start takes {t_make:.0f} s", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "measure", "run", "all", "digest"])
    ap.add_argument("--task", choices=cs.TASKS)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "measure":
        measure()
    elif a.cmd == "run":
        run(a.task, a.arm, a.seed)
    elif a.cmd == "all":
        run_all(a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
