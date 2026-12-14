"""CS4: a hold switch on the loop cell (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs4_hold_switch.txt (9:01 am Sydney time).

Our cell always moves toward the voltage its inputs point to; it cannot do nothing. Here every cell of the looped
layer gets one more switch, in series between its node and all of its links. A loop cell's small step was
    v <- a v + (1 - a) target,   a = exp(-G dt / C),
and is now the same with a = exp(-m G dt / C), where m in (0, 1) is the switch's gate. Shut, the capacitor holds its
charge; open, the cell is CS2g's K3 cell as before. The target is not changed. The switch is worked by a control node
that sees the sources its cell sees through tied links of its own and has no capacitance to speak of.

  H3   CS2h's K3 for the task, with a hold switch on every cell of the looped layer.
Runs: the cups (seeds 1-6), LATEST, TOGGLE, COUNT3 and CS3's planner task (seeds 1-3). Processors only.

usage (from lane_bench/):
  python -I -B -u circuit_hold.py check
  python -I -B -u circuit_hold.py run --task SHELL|LATEST|TOGGLE|COUNT3|PLAN --seed 1
  python -I -B -u circuit_hold.py all [--jobs 18]
  python -I -B -u circuit_hold.py digest
"""
import argparse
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
import circuit_state2g as c2g  # noqa: E402
import circuit_state2h as h  # noqa: E402
import circuit_plan as cp  # noqa: E402

OUT = HERE / "results" / "circuit_hold"
NETS = Path.home() / "Documents" / "data" / "state"          # trained networks, outside the repository (CS2i's folder)
MARKS = "pass_marks_cs4_hold_switch.txt"
ARM = "H3"
CUPS, OTHERS, PLAN, FAR = h.CUPS, h.OTHERS, h.PLAN, cs.FAR
SEEDS, MORE = cs.SEEDS, (4, 5, 6)
LONG, SHORT = 6000, 2000
OPEN_ARG = 2.0                                               # the switches start with a mean gate argument of +2
RUNS = ([(CUPS, s) for s in SEEDS + MORE] + [(t, s) for t in OTHERS for s in SEEDS] + [(PLAN, s) for s in SEEDS])
K3_UNDER = {1: 4100, 2: 2800, 3: 2700}                       # CS2g: K3's first update with the loss under 0.05


# ------------------------------------------------------------------------------------ the switch
class HoldGate(nn.Module):
    """The control nodes of a layer's hold switches. A control node sees the sources its cell sees (columns a..b)
    through tied links of its own: g(1 + t) to the high rail and g(1 - t) to the low on a source's rising gate, and the
    other way round on its falling gate, so the node's total conductance does not depend on the signals. Its voltage
    is where its links put it. The switch's gate is a rising gate on that voltage: sigmoid(gain (u - centre))."""

    def __init__(self, width, d_in, a, b, seed):
        super().__init__()
        self.width, self.d_in, self.a, self.b = width, d_in, a, b
        gen = torch.Generator().manual_seed(seed * 83 + 29)
        m = b - a
        self.logit_g = nn.Parameter(0.45 * torch.randn(width, m, generator=gen))
        self.pair = nn.Parameter(0.8 * torch.randn(width, m, generator=gen))
        self.rest = nn.Parameter(torch.zeros(2, width))      # the two rest conductances, as 0.25 exp(.)
        self.register_buffer("centre", torch.full((width,), 0.5))
        self.register_buffer("gain", torch.ones(()))

    def voltage(self, src):
        """The control nodes' voltages as a share of the high rail, for a batch of source signals (B, 2 d_in)."""
        d, a, b = self.d_in, self.a, self.b
        r, f = src[:, a:b], src[:, d + a:d + b]
        g = torch.sigmoid(self.logit_g) / (b - a)
        t = torch.tanh(self.pair)
        hi, lo = (g * (1 + t)).T, (g * (1 - t)).T
        rest = 0.25 * torch.exp(self.rest)
        up = r @ hi + f @ lo + rest[0]
        dn = r @ lo + f @ hi + rest[1]
        return up / (up + dn)

    def forward(self, src):
        return torch.sigmoid(self.gain * (self.voltage(src) - self.centre))


class HoldNet(c2g.TiedNet):
    """CS2g's K3 with a hold switch on the looped layer. force: None, or a number that every switch's gate is held
    at (1.0 is K3 itself, 0.0 is every loop cell holding its charge); used by the start-up run and the selftest."""

    force = None

    def run_beats(self, X, state=None, record=None):
        """circuit_state.StateCircuit.forward with the hold switch on the looped layer, the state taken as an
        argument and handed back. record: a list that gets, for every beat, the mean over the small steps of the
        switches' gates (B, cells) and of the control voltages (B, cells)."""
        B, T, NC = X.shape
        P = [layer.physical() for layer in self.layers]
        Pout = self.Lout.physical()
        C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(self.c_in.float())
        g_in = torch.sigmoid(self.w_leak_in.float())
        a_in = torch.exp(-g_in * (cs.DT_SUB / C_in))
        b_in = (1.0 - a_in) / g_in.clamp_min(1e-12)
        k_in = (cs.K_MAX * torch.sigmoid(self.in_gain)).float()
        v_in, vs, vo = c2c._rest(self, B) if state is None else state
        vs = list(vs)
        zeros = torch.zeros(B, NC)
        reg, beta, top, outs = vs[-1], self.beta.float(), len(self.widths), []
        loop = top - 1
        for t in range(T):
            I = X[:, t].float() * k_in
            rr, rf = self._gates(top, reg)                   # the register's two gates, fixed for the beat
            if self.cut:
                rr, rf = torch.zeros_like(rr), torch.zeros_like(rf)
            ms, us = [], []
            for _ in range(cs.S_SUB):
                v_new = a_in * v_in + b_in * I
                r, f = [self._gates(0, 0.5 * (v_in + v_new))[0]], [zeros]
                v_in = v_new
                for k, layer in enumerate(self.layers):
                    src = torch.cat(r + [rr] + f + [rf], -1)
                    if k == loop:
                        Wm, g_bias, g_leak, C = P[k]
                        G = src @ Wm.T
                        up = G[..., :layer.width] + g_bias
                        tot = (up + G[..., layer.width:] + g_leak).clamp_min(1e-12)
                        log_a = -tot * (cs.DT_SUB / C)
                        if self.force is None:
                            m = self.hold(src)
                        else:
                            m = torch.full_like(log_a, float(self.force))
                        if record is not None:
                            ms.append(m.detach())
                            us.append(self.hold.voltage(src).detach())
                        log_a = log_a * m                    # the hold switch: the same target, reached m times as fast
                        a, b = torch.exp(log_a), (-torch.expm1(log_a)) * (up * cs.ly.V_S) / tot
                    else:
                        a, b = cs._coeffs(P[k], layer.width, src)
                    v_new = a * vs[k] + b
                    rk, fk = self._gates(k + 1, 0.5 * (vs[k] + v_new))
                    r.append(rk)
                    f.append(fk)
                    vs[k] = v_new
                a, b = cs._coeffs(Pout, self.K, torch.cat(r + f, -1))
                vo = a * vo + b
            reg = vs[-1]
            outs.append(beta * vo)
            if record is not None:
                record.append((torch.stack(ms).mean(0), torch.stack(us).mean(0)))
        return torch.stack(outs, 1), (v_in, vs, vo)

    def forward(self, X):
        return self.run_beats(X)[0]


def open_start(net, task, seed):
    """Set the switches' centres and gain from a short run with every switch open (K3 itself): the gain so that the
    gate's argument varies by about one across cells and beats, and never more than K3's own gate gain; each centre
    so that its switch's argument averages OPEN_ARG. No answers are used."""
    rng = np.random.default_rng([seed, 79, cs.TASKS.index(task)])
    X = torch.from_numpy(h.lanes(task, c2c.CAL_B, c2c.CAL_BEATS, rng))
    rec = []
    net.force = 1.0
    with torch.no_grad():
        net.run_beats(X, record=rec)
        u = torch.stack([r[1] for r in rec[c2c.CAL_FROM:]])   # (beats, B, cells)
        mean = u.mean((0, 1))
        spread = (u - mean).pow(2).mean().sqrt().item()
        gain = min(1.0 / max(spread, 1e-6), float(net.kgain[1]))
        net.hold.gain.fill_(gain)
        net.hold.centre.copy_(mean - OPEN_ARG / gain)
    net.force = None
    return net


def hold_net(task, seed):
    net = h.k3(task, seed)
    net.__class__ = HoldNet
    C = net.layers[1]
    net.hold = HoldGate(C.width, C.d_in, C.a, C.b, seed)
    return open_start(net, task, seed)


def make(task, arm, seed):
    assert arm == ARM
    return hold_net(task, seed)


def train(task, seed, updates=None):
    if task != PLAN:
        return c2.train_copy(task, ARM, seed, updates or (LONG if task == CUPS else SHORT), maker=make)
    h.loop_width(PLAN)                                       # before the maker is swapped (CS2i, NOTE 1)
    keep = cp.make
    cp.make = lambda a, s: hold_net(PLAN, s)  # noqa: E731
    try:
        return cp.train(ARM, seed, updates or cp.UPDATES)    # CS3's practice, with this network
    finally:
        cp.make = keep


def net_path(task, seed):
    return NETS / f"h3_{task}_s{seed}.pt"


def load(task, seed, path=None):
    """A run's network as it was after practice."""
    net = hold_net(task, seed)
    net.load_state_dict(torch.load(path or net_path(task, seed)))
    return net


def switches(net, task):
    """How far open the switches are on CS1's test streams: the mean gate over all beats, on the beats that carry an
    action (in the cups game, a swap) and on the empty beats, and on the action beats that change the state and
    those that do not (a swap of the two cups without the ball)."""
    rng = np.random.default_rng([cs.BENCH_SEED, 99, cs.TASKS.index(task)])
    X, y, sym = cs.streams(task, 50, cs.T_TEST, rng)
    rec = []
    with torch.no_grad():
        net.run_beats(torch.from_numpy(X), record=rec)
    m = torch.stack([r[0].mean(-1) for r in rec], 1).numpy()  # (B, T)
    act = sym < len(cs.ACTIONS[task])
    prev = np.concatenate([np.zeros((len(y), 1), dtype=y.dtype), y[:, :-1]], 1)
    moved = y != prev
    mean = lambda k: round(float(m[k].mean()), 4) if k.any() else None  # noqa: E731
    return dict(all=mean(np.ones_like(act)), action=mean(act), empty=mean(~act), action_change=mean(act & moved),
                action_same=mean(act & ~moved), action_beats=int(act.sum()), empty_beats=int((~act).sum()),
                change_beats=int(moved.sum()))


# ------------------------------------------------------------------------------------ runs
def run(task, seed):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    start = hold_net(task, seed)
    net, log, seconds = train(task, seed)
    NETS.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), net_path(task, seed))
    res = dict(task=task, arm=ARM, seed=seed, updates=len(log) * 100, trained=c2g.trained_numbers(net),
               widths=list(net.widths), gain=round(float(net.hold.gain), 3), log=log, seconds=seconds)
    if task == PLAN:
        res.update(normal=cp.bench(net, "NORMAL"), slow=cp.bench(net, "SLOW"), normal_cut=cp.bench(net, "NORMAL", cut=True))
        tail = f"normal {res['normal']} slow {res['slow']}"
    else:
        res.update(bands=cs.bench(net, task), bands_cut=cs.bench(net, task, cut=True),
                   switch_start=switches(start, task), switch_end=switches(net, task))
        if task == CUPS:
            res["long"] = c2b.long_test(net, task)
        tail = (f"bands {res['bands']} loop cut {res['bands_cut']} switches {res['switch_end']}"
                + (f" long {res['long']}" if task == CUPS else ""))
    (OUT / f"{ARM}_{task}_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[{ARM} {task} s{seed}] {tail}", flush=True)


def run_all(jobs):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo = [r for r in RUNS if not (OUT / f"{ARM}_{r[0]}_s{r[1]}.json").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live, bad = [], 0
    while todo or live:
        while todo and len(live) < jobs:
            t, s = todo.pop(0)
            log = open(OUT / "logs" / f"{ARM}_{t}_s{s}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_hold.py"), "run", "--task", t, "--seed", str(s)]
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log, (t, s)))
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
    for p in sorted(OUT.glob(f"{ARM}_*_s?.json")):
        r = json.loads(p.read_text())
        res[(r["task"], r["seed"])] = r
    lines = [f"CS4 (circuit_hold.py; {MARKS}): a hold switch on the loop cell. H3 is CS2h's K3 for the task with a hold "
             "switch on every cell of the looped layer.",
             f"CS1's tasks: per cent of beats with the right state, by band of beats, on {cs.B_TEST} fresh streams of "
             f"{cs.T_TEST} beats (bench seed {cs.BENCH_SEED}); 'cut': the loop cut, beats 129-256.",
             f"'long': {cs.B_TEST} fresh streams of {c2b.LONG_T} beats, per cent right on beats {c2b.LONG_T // 2 + 1}-"
             f"{c2b.LONG_T}; 'whole': streams right on every beat. 'trained': numbers that practice changes.",
             "'open': the mean of the switches' gates on the test streams (1 is open, 0 is shut), on the beats that carry "
             "an action ('act'; in the cups game, a swap) and on the empty beats, at the start and after practice; and "
             "after practice on the action beats that change the state ('chg') and those that do not ('same').",
             "",
             "task    seed updates trained cells   1-32  33-64 65-128 129-256     cut    loss <0.05 at    long whole "
             "s/update | open at start: act empty | after: act empty   chg  same"]
    for t, s in RUNS:
        r = res.get((t, s))
        if r is None or t == PLAN:
            continue
        b = r["bands"]
        fu = c2.first_under(r["log"])
        lg = f"{r['long']['late_pct']:7.2f} {r['long']['perfect_streams']:5d}" if "long" in r else "      -     -"
        w0, w1 = r["switch_start"], r["switch_end"]
        opt = lambda v: "    -" if v is None else f"{v:5.3f}"  # noqa: E731
        lines.append(f"{t:7s} {s:4d} {r['updates']:7d} {r['trained']:7,d} {r['widths'][1]:5d} {b['1-32']:6.2f} "
                     f"{b['33-64']:6.2f} {b['65-128']:6.2f} {b[FAR]:7.2f} {r['bands_cut'][FAR]:7.2f} "
                     f"{r['log'][-1]['loss']:7.4f} {(str(fu) if fu else '-'):>8s} {lg} {r['seconds'] / r['updates']:8.3f} | "
                     f"{w0['action']:18.3f} {w0['empty']:5.3f} | {w1['action']:10.3f} {w1['empty']:5.3f} "
                     f"{opt(w1['action_change'])} {opt(w1['action_same'])}")
    lines += ["", "The planner task (CS3's practice and tests). NORMAL: beats 129-256 and whole shapes; SLOW: all beats and "
                  "whole shapes; 'cut': NORMAL beats 129-256 with the loop cut.",
              "seed trained cells | NORMAL 129-256 shapes | SLOW    all shapes |    cut    loss <0.05 at s/update"]
    for s in SEEDS:
        r = res.get((PLAN, s))
        if r is None:
            continue
        n, sl = r["normal"], r["slow"]
        fu = c2.first_under(r["log"])
        lines.append(f"{s:4d} {r['trained']:7,d} {r['widths'][1]:5d} | {n[FAR]:14.2f} {n['whole_shapes_pct']:6.2f} | "
                     f"{sl['all']:11.2f} {sl['whole_shapes_pct']:6.2f} | {r['normal_cut'][FAR]:6.2f} {r['log'][-1]['loss']:7.4f} "
                     f"{(str(fu) if fu else '-'):>8s} {r['seconds'] / r['updates']:8.3f}")
    word = lambda ok: "not all in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    full = lambda v, ok: None if len(v) < len(SEEDS) else all(ok(x) for x in v)  # noqa: E731
    far = lambda t, seeds: [res[(t, s)]["bands"][FAR] for s in seeds if (t, s) in res]  # noqa: E731
    late = lambda seeds: [res[(CUPS, s)]["long"]["late_pct"] for s in seeds if (CUPS, s) in res]  # noqa: E731
    under = lambda seeds: [c2.first_under(res[(CUPS, s)]["log"]) for s in seeds if (CUPS, s) in res]  # noqa: E731
    v1, v2, v3 = far(CUPS, SEEDS), late(SEEDS), under(SEEDS)
    lines += ["", "MARKS (each on every one of seeds 1-3)",
              f"  H1  the cups, beats 129-256 {v1}: {word(full(v1, lambda x: x >= 90.0))}",
              f"  H2  the cups, the long test's beats 1,025-2,048 {v2}: {word(full(v2, lambda x: x >= 90.0))}",
              f"  H3  the cups, first update with the loss under 0.05 {v3} (K3: {[K3_UNDER[s] for s in SEEDS]}; the mark "
              f"is 2,000 or sooner): {word(full(v3, lambda x: x is not None and x <= 2000))}"]
    oks = []
    for t in OTHERS:
        v = far(t, SEEDS)
        oks.append(full(v, lambda x: x >= 90.0))
        lines.append(f"  HK  {t}, beats 129-256 {v}: {word(oks[-1])}")
    lines.append(f"  HK overall: {word(None if any(o is None for o in oks) else all(oks))}")
    pn = [res[(PLAN, s)]["normal"][FAR] for s in SEEDS if (PLAN, s) in res]
    ps = [res[(PLAN, s)]["slow"]["all"] for s in SEEDS if (PLAN, s) in res]
    lines.append(f"  HP  the planner task, NORMAL {pn} SLOW {ps}: "
                 f"{word(None if len(pn) < len(SEEDS) else all(x >= 90.0 for x in pn + ps))}")
    sw = [(s, res[(CUPS, s)]["switch_end"]["action"], res[(CUPS, s)]["switch_end"]["empty"]) for s in SEEDS + MORE
          if (CUPS, s) in res]
    passed = [s for s in SEEDS + MORE if (CUPS, s) in res and res[(CUPS, s)]["bands"][FAR] >= 90.0]
    shut = [s for s, a, e in sw if s in passed and e < a]
    lines += [f"  Seeds 4-6, reported: beats 129-256 {far(CUPS, MORE)}, long test {late(MORE)}, loss under 0.05 at "
              f"{under(MORE)}",
              f"  The switches after practice on the cups (seed, mean gate on swap beats, mean gate on empty beats): {sw}",
              f"  My guess was: more shut on empty beats than on swap beats on every seed that passes. Seeds at 90% or more "
              f"on beats 129-256: {passed}; of those, more shut on empty beats: {shut}"]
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
    X = torch.from_numpy(cs.streams(CUPS, 6, 14, rng)[0])
    net, k3 = hold_net(CUPS, 1), h.k3(CUPS, 1)
    with torch.no_grad():
        zk = k3(X)
        net.force = 1.0
        z_open = net(X)
        net.force = 0.0
        z_shut, (_, vs_shut, _) = net.run_beats(X)
        net.force = None
        z = net(X)
    say("1. with every switch open the network is CS2g's K3, answer for answer", torch.allclose(z_open, zk, atol=1e-6),
        f"largest difference {(z_open - zk).abs().max().item():.1e}")
    say("2. with every switch shut the loop cells keep the voltage they rest at through 14 beats, and the answers "
        "differ from K3's", torch.equal(vs_shut[1], torch.full_like(vs_shut[1], 0.5))
        and (z_shut - zk).abs().max().item() > 1e-3)
    rec = []
    with torch.no_grad():
        Xc = torch.from_numpy(h.lanes(CUPS, 64, 12, np.random.default_rng(9)))
        net.run_beats(Xc, record=rec)
        m = torch.stack([r[0] for r in rec[4:]])
        arg = net.hold.gain * (torch.stack([r[1] for r in rec[4:]]) - net.hold.centre)
    say("3. the switches start mostly open and differ a little from beat to beat: mean gate between 0.75 and 0.95, "
        "the gate's argument spread between 0.6 and 1.6, the gain no more than K3's own gate gain",
        0.75 < m.mean().item() < 0.95 and 0.6 < arg.std().item() < 1.6 and float(net.hold.gain) <= float(net.kgain[1]) + 1e-6,
        f"mean gate {m.mean().item():.3f}, argument mean {arg.mean().item():.2f} spread {arg.std().item():.2f}, gain "
        f"{float(net.hold.gain):.1f} (K3's {float(net.kgain[1]):.1f})")
    say("4. the answers differ only a little from K3's at the start, and earlier beats do not depend on later lanes",
        (z - zk).abs().max().item() < 0.5 * zk.abs().max().item()
        and torch.allclose(z[:, :7], net(X[:, :7]), atol=1e-5),
        f"largest difference from K3 {(z - zk).abs().max().item():.3f} of {zk.abs().max().item():.3f}")
    Xb, yb, _ = cs.streams(CUPS, 16, 16, rng)
    loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, cs.CLASSES[CUPS]), torch.from_numpy(yb).reshape(-1))
    loss.backward()
    grads = [net.hold.logit_g.grad, net.hold.pair.grad, net.hold.rest.grad, net.layers[1].pair.grad]
    net.cut = True
    with torch.no_grad():
        zc = net(X)
    net.cut = False
    say("5. one update's learning signal is finite and reaches the switches' links and the cells' links; cutting the "
        "loop changes the answers", all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
        and (z - zc).abs().max().item() > 1e-4, f"loss {loss.item():.4f}")
    sizes, fine = {}, True
    h.loop_width.cache_clear()
    for task in OTHERS + (PLAN,):
        n2 = hold_net(task, 1)
        K = cp.K if task == PLAN else cs.CLASSES[task]
        Xt = torch.from_numpy(h.lanes(task, 4, 10, rng))
        with torch.no_grad():
            fine &= n2(Xt).shape == (4, 10, K)
        sizes[task] = (n2.widths[1], c2g.trained_numbers(n2))
    h.loop_width.cache_clear()
    pnet, plog, _ = train(PLAN, 1, updates=1)
    say("6. the network builds for LATEST, TOGGLE, COUNT3 and the planner task; one update of CS3's practice runs from "
        "a cold start and CS3's own maker is put back", fine and len(plog) == 1 and np.isfinite(plog[0]["loss"])
        and cp.make.__name__ == "make" and isinstance(pnet, HoldNet), f"(looped cells, trained numbers) {sizes}; the "
        f"cups network trains {c2g.trained_numbers(net):,} numbers, K3 {c2g.trained_numbers(k3):,}")
    sw = switches(net, CUPS)
    say("7. 18 planned runs, none twice; the switch report counts every beat of its streams",
        len(RUNS) == 18 and len(set(RUNS)) == 18 and sw["action_beats"] + sw["empty_beats"] == 50 * cs.T_TEST
        and sw["action_same"] is not None, f"{sw}")
    import tempfile
    n4 = hold_net(CUPS, 2)
    with torch.no_grad():
        z_before = n4(X)
    opt4 = torch.optim.Adam(n4.parameters(), lr=0.02)
    Xb, yb, _ = cs.streams(CUPS, 16, 16, rng)
    F.cross_entropy(n4(torch.from_numpy(Xb)).reshape(-1, cs.CLASSES[CUPS]), torch.from_numpy(yb).reshape(-1)).backward()
    opt4.step()
    with torch.no_grad():
        z_after = n4(X)
    with tempfile.TemporaryDirectory() as d:
        torch.save(n4.state_dict(), Path(d) / "n.pt")
        back = load(CUPS, 2, Path(d) / "n.pt")
        with torch.no_grad():
            same = torch.equal(back(X), z_after)
    say("8. a network saved after one update loads back, into a network built from the same seed, with the answers it "
        "had when saved, which are not the answers it started with", same and not torch.equal(z_after, z_before))
    torch.set_num_threads(1)
    n3 = hold_net(CUPS, 2)
    opt = torch.optim.Adam(n3.parameters(), lr=1e-9)
    t0 = time.perf_counter()
    for _ in range(3):
        Xb, yb, _ = cs.streams(CUPS, cs.B_TRAIN, cs.T_TRAIN, rng)
        loss = F.cross_entropy(n3(torch.from_numpy(Xb)).reshape(-1, cs.CLASSES[CUPS]), torch.from_numpy(yb).reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    dt = (time.perf_counter() - t0) / 3
    print(f"  timing on the cups: {dt:.3f} s an update on one thread ({dt * LONG / 60:.0f} min for {LONG:,})", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--task", choices=(CUPS,) + OTHERS + (PLAN,))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=18)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.task, a.seed)
    elif a.cmd == "all":
        run_all(a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
