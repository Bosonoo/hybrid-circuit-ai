"""CS1: can the circuit keep real state by itself? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs1_circuit_state.txt (1:28 am Sydney time,
with its NOTEs).

A stream of symbols, one a beat, one lane a symbol. Half the beats carry a filler; the others carry an action that
changes a small state. After every beat the network says the present state.
  LATEST  (control)  the last value written (a set-and-reset latch does it)
  TOGGLE             a bit that flips
  COUNT3             a count that goes round a cycle of three
  SHELL              which of three cups hides the ball, as cups are swapped
Arms:
  G    a GRU reading the lanes as numbers, with a linear readout
  L    hand_toy.py's L0 cascade for symbol lanes: layered.py's two-gate ConductanceLayer, four layers, a narrow fast
       layer C on top, an output cell a class. Nothing a cell holds can reach the layers below it.
  LF   L plus an inner loop: C's voltages at the end of a beat are sources for every layer during the next beat
Practice: 2,000 updates of 64 fresh streams of 32 beats. Test: 200 fresh streams of 256 beats, scored in bands of
beats. Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u circuit_state.py check
  python -I -B -u circuit_state.py run --task LATEST|TOGGLE|COUNT3|SHELL --arm G|L|LF --seed 1 [--updates 2000]
  python -I -B -u circuit_state.py all [--jobs 24]        every run that has no result file yet, side by side
  python -I -B -u circuit_state.py digest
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

import layered as ly  # noqa: E402
from model.circuit import K_MAX  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "circuit_state"
S_SUB = 4                                                  # exact substeps a beat
DT_SUB = 0.02 / S_SUB
W, RC = 48, 16                                             # LF's layer width; cells in the top layer C
ACTIONS = {"LATEST": ("W1", "W2", "W3", "W4"), "TOGGLE": ("T",), "COUNT3": ("P",), "SHELL": ("S12", "S23", "S13")}
CLASSES = {"LATEST": 5, "TOGGLE": 2, "COUNT3": 3, "SHELL": 3}
TASKS = tuple(ACTIONS)
ARMS = ("G", "L", "LF")
SEEDS = (1, 2, 3)
SWAP = np.array([[1, 0, 2], [0, 2, 1], [2, 1, 0]])         # SHELL: where the ball goes under S12, S23, S13
B_TRAIN, T_TRAIN, UPDATES = 64, 32, 2000
B_TEST, T_TEST, BENCH_SEED = 200, 256, 7
BANDS = (("1-32", 0, 32), ("33-64", 32, 64), ("65-128", 64, 128), ("129-256", 128, 256))
FAR = "129-256"
CHANCE = {t: 100.0 / CLASSES[t] for t in TASKS}


def lanes_of(task):
    return len(ACTIONS[task]) + 2


# ------------------------------------------------------------------------------------ the streams
def step_state(task, s, a):
    """The state after symbol a (0 .. actions-1 are actions; the two after them are fillers)."""
    nA = len(ACTIONS[task])
    act = a < nA
    if task == "LATEST":
        return np.where(act, a + 1, s)
    if task == "TOGGLE":
        return np.where(act, 1 - s, s)
    if task == "COUNT3":
        return np.where(act, (s + 1) % 3, s)
    return np.where(act, SWAP[np.minimum(a, nA - 1), s], s)


def streams(task, B, T, rng):
    """B fresh streams of T beats: the lanes (B, T, lanes) and the state after each beat (B, T)."""
    nA = len(ACTIONS[task])
    sym = np.where(rng.random((B, T)) < 0.5, rng.integers(0, nA, (B, T)), nA + rng.integers(0, 2, (B, T)))
    state = np.zeros((B, T), dtype=np.int64)
    s = np.zeros(B, dtype=np.int64)
    for t in range(T):
        s = step_state(task, s, sym[:, t])
        state[:, t] = s
    X = np.zeros((B, T, nA + 2), dtype=np.float32)
    np.put_along_axis(X, sym[..., None], 1.0, -1)
    return X, state, sym


# ------------------------------------------------------------------------------------ the networks
class StateGRU(nn.Module):
    def __init__(self, task, seed, H):
        super().__init__()
        torch.manual_seed(seed * 7 + 3)
        self.gru = nn.GRU(lanes_of(task), H, batch_first=True)
        self.head = nn.Linear(H, CLASSES[task])

    def forward(self, X):
        y, _ = self.gru(X)
        return self.head(y)

    def trainable(self):
        return sum(p.numel() for p in self.parameters())


def _set_cap(layer, lo, hi, gen):
    """Start a layer's capacitances log-uniformly between lo and hi (hand_toy.py's rule)."""
    with torch.no_grad():
        C = torch.exp(math.log(lo) + torch.rand(layer.width, generator=gen, dtype=torch.float64) * math.log(hi / lo))
        u = (torch.log(C / layer.cap_lo) / layer.log_span).clamp(1e-5, 1.0 - 1e-5)
        layer.c.copy_(torch.log(u / (1.0 - u)))


def _coeffs(P, width, s_mid):
    Wm, g_bias, g_leak, C = P
    G = s_mid @ Wm.T
    up = G[..., :width] + g_bias
    tot = (up + G[..., width:] + g_leak).clamp_min(1e-12)
    log_a = -tot * (DT_SUB / C)
    return torch.exp(log_a), (-torch.expm1(log_a)) * (up * ly.V_S) / tot


class StateCircuit(nn.Module):
    """hand_toy.py's L0 cascade for symbol lanes. Each layer's sources are the lanes, every layer below it, and
    last the register: the top layer C's voltages at the end of the beat before. With loop=False the register's links
    are masked to zero, so nothing a cell holds reaches the layers below it."""

    def __init__(self, task, loop, seed, width):
        super().__init__()
        torch.manual_seed(seed)
        dev = torch.device("cpu")
        NC, K = lanes_of(task), CLASSES[task]
        self.NC, self.K, self.loop, self.cut, self.reg_override = NC, K, loop, False, None
        f64 = dict(dtype=torch.float64)
        self.in_gain = nn.Parameter(torch.zeros((), **f64))
        self.c_in = nn.Parameter(torch.full((NC,), -8.0, **f64))
        self.w_leak_in = nn.Parameter(torch.full((NC,), _logit(0.9), **f64))
        self.widths = [width] * 4 + [RC]
        kw = dict(rise_only_first=NC, log_cap=True, cap_hi=2.0)
        self.layers = nn.ModuleList()
        self.gate_a, self.gate_b = nn.ParameterList(), nn.ParameterList()
        a, b = ly._init_node_gates(NC, 2, seed * 31 + 100, dev, identity=True)
        self.gate_a.append(nn.Parameter(a))
        self.gate_b.append(nn.Parameter(b))
        d = NC
        for k, w in enumerate(self.widths):
            self.layers.append(ly.ConductanceLayer(d + RC, w, 2, seed + 1 + k, dev, **kw))
            a, b = ly._init_node_gates(w, 2, seed * 31 + 101 + k, dev)
            self.gate_a.append(nn.Parameter(a))
            self.gate_b.append(nn.Parameter(b))
            d += w
        self.Lout = ly.ConductanceLayer(d, K, 2, seed + 9, dev, **kw)
        gen = torch.Generator().manual_seed(seed * 53 + 7)
        for layer in list(self.layers) + [self.Lout]:
            self._scale_init(layer, gen)
        _set_cap(self.layers[-1], 0.002, 0.006, gen)         # C follows within a beat
        _set_cap(self.Lout, 0.002, 0.006, gen)               # so does the output (pass marks, NOTE 1)
        if not loop:
            with torch.no_grad():
                for layer in self.layers:
                    d_in = layer.d_in
                    layer.mask[:, d_in - RC:d_in] = 0.0
                    layer.mask[:, 2 * d_in - RC:] = 0.0
        self.beta = nn.Parameter(torch.tensor(8.0, **f64))

    def _scale_init(self, layer, gen):
        """hand_toy.py's starting values: the lane links share a conductance of about 0.3 among the gates usually on
        (here one lane is on at a time); the links from cells start by layered.py's fan-in rule."""
        NC, d_in = self.NC, layer.d_in
        nh = d_in - NC
        with torch.no_grad():
            w_in = _logit(0.3)
            layer.w_up[:, :NC] = w_in + 0.5 * torch.randn(layer.width, NC, generator=gen)
            layer.w_dn[:, :NC] = w_in + 0.5 * torch.randn(layer.width, NC, generator=gen)
            if nh:
                w_h = _logit(min(max(1.0 / (0.3 * 2 * nh), 1e-5), 0.5))
                for lo in (NC, d_in + NC):
                    layer.w_up[:, lo:lo + nh] = w_h + 0.5 * torch.randn(layer.width, nh, generator=gen)
                    layer.w_dn[:, lo:lo + nh] = w_h + 0.5 * torch.randn(layer.width, nh, generator=gen)

    def trainable(self):
        tot = sum(p.numel() for p in self.parameters())
        dead = sum(2 * int((layer.mask == 0).sum().item()) for layer in list(self.layers) + [self.Lout])
        return tot - dead

    def _gates(self, k, m):
        """Rising and falling gate signals of source group k (0: the lanes' followers; k + 1: layer k)."""
        a, b, n = self.gate_a[k].float(), self.gate_b[k].float(), m.shape[-1]
        return torch.sigmoid(a[:n] * m + b[:n]), torch.sigmoid(a[n:] * m + b[n:])

    def forward(self, X):
        """X: (B, T, lanes). Returns the logits after every beat, (B, T, classes). Beat by beat, substep by substep."""
        B, T, NC = X.shape
        P = [layer.physical() for layer in self.layers]
        Pout = self.Lout.physical()
        C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(self.c_in.float())
        g_in = torch.sigmoid(self.w_leak_in.float())
        a_in = torch.exp(-g_in * (DT_SUB / C_in))
        b_in = (1.0 - a_in) / g_in.clamp_min(1e-12)
        k_in = (K_MAX * torch.sigmoid(self.in_gain)).float()
        v_in = torch.zeros(B, NC)
        vs = [torch.full((B, w), 0.5) for w in self.widths]
        vo = torch.full((B, self.K), 0.5)
        zeros = torch.zeros(B, NC)
        reg, beta, top, outs = vs[-1], self.beta.float(), len(self.widths), []
        for t in range(T):
            I = X[:, t].float() * k_in
            if self.reg_override is not None:
                reg = self.reg_override[:, t]
            rr, rf = self._gates(top, reg)                   # the register's two gates, fixed for the beat
            if self.cut:
                rr, rf = torch.zeros_like(rr), torch.zeros_like(rf)
            for _ in range(S_SUB):
                v_new = a_in * v_in + b_in * I
                r, f = [self._gates(0, 0.5 * (v_in + v_new))[0]], [zeros]
                v_in = v_new
                for k, layer in enumerate(self.layers):
                    a, b = _coeffs(P[k], layer.width, torch.cat(r + [rr] + f + [rf], -1))
                    v_new = a * vs[k] + b
                    rk, fk = self._gates(k + 1, 0.5 * (vs[k] + v_new))
                    r.append(rk)
                    f.append(fk)
                    vs[k] = v_new
                a, b = _coeffs(Pout, self.K, torch.cat(r + f, -1))
                vo = a * vo + b
            reg = vs[-1]
            outs.append(beta * vo)
        return torch.stack(outs, 1)


@functools.lru_cache(maxsize=None)
def sizes(task):
    """LF has width W. L's width and G's hidden size are the ones whose trainable counts come nearest to LF's."""
    target = StateCircuit(task, True, 1, W).trainable()
    wl = min(range(W, W + 24), key=lambda w: abs(StateCircuit(task, False, 1, w).trainable() - target))
    NC, K = lanes_of(task), CLASSES[task]
    h = min(range(16, 400), key=lambda H: abs(3 * H * H + 3 * H * NC + 6 * H + (H + 1) * K - target))
    return dict(LF=W, L=wl, G=h)


def make(task, arm, seed, size=None):
    size = size or sizes(task)[arm]
    return StateGRU(task, seed, size) if arm == "G" else StateCircuit(task, arm == "LF", seed, size)


# ------------------------------------------------------------------------------------ practice
def train(task, arm, seed, updates=UPDATES, B=B_TRAIN, T=T_TRAIN, quiet=False):
    torch.manual_seed(seed)
    net = make(task, arm, seed)
    lr0 = 1e-3 if arm == "G" else 0.02
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    rng = np.random.default_rng([seed, 31, TASKS.index(task)])
    K = CLASSES[task]
    if not quiet:
        print(f"circuit_state {task} {arm} s{seed}: {net.trainable():,} trainable, {lanes_of(task)} lanes, {K} classes; "
              f"{updates} updates of {B} streams x {T} beats, lr {lr0}", flush=True)
    log, recent, t0 = [], [], time.perf_counter()
    for u in range(updates):
        X, y, _ = streams(task, B, T, rng)
        X, y = torch.from_numpy(X), torch.from_numpy(y)
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        logits = net(X)
        loss = F.cross_entropy(logits.reshape(-1, K), y.reshape(-1))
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
                print(f"{time.strftime('%H:%M:%S')} {task} {arm} s{seed} update {u + 1:5d}/{updates}  loss {a[0]:.4f} "
                      f"({100 * a[1]:.2f}% right)  {(time.perf_counter() - t0) / (u + 1):.3f} s/update", flush=True)
    return net, log, round(time.perf_counter() - t0, 1)


# ------------------------------------------------------------------------------------ the test
def bench(net, task, B=B_TEST, T=T_TEST, seed=BENCH_SEED, cut=False):
    """Per cent of beats with the right state, by band of beats, on fresh streams eight times the practised length.
    The streams depend on the task and the bench seed only, so every arm and seed meets the same ones."""
    rng = np.random.default_rng([seed, 99, TASKS.index(task)])
    X, y, _ = streams(task, B, T, rng)
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    if cut:
        net.cut = True
    with torch.no_grad():
        right = (net(X).argmax(-1) == y).float()
    if cut:
        net.cut = False
    return {name: round(100.0 * right[:, lo:hi].mean().item(), 2) for name, lo, hi in BANDS if hi <= T}


def run(task, arm, seed, updates):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    net, log, seconds = train(task, arm, seed, updates)
    res = dict(task=task, arm=arm, seed=seed, updates=updates, trainable=net.trainable(), size=sizes(task)[arm],
               bands=bench(net, task), log=log, seconds=seconds)
    if arm == "LF":
        res["bands_cut"] = bench(net, task, cut=True)
    tag = "" if updates == UPDATES else f"_u{updates}"
    (OUT / f"{task}_{arm}_s{seed}{tag}.json").write_text(json.dumps(res, indent=1))
    print(f"[{task} {arm} s{seed}] bands {res['bands']}" + (f" loop cut {res['bands_cut']}" if arm == "LF" else ""),
          flush=True)


def run_all(jobs, updates):
    """Every run that has no result file yet, as separate one-thread processes, `jobs` at a time."""
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    tag = "" if updates == UPDATES else f"_u{updates}"
    todo = [(t, a, s) for a in ("LF", "L", "G") for t in TASKS for s in SEEDS
            if not (OUT / f"{t}_{a}_s{s}{tag}.json").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live, bad = [], 0
    while todo or live:
        while todo and len(live) < jobs:
            t, a, s = todo.pop(0)
            log = open(OUT / "logs" / f"{t}_{a}_s{s}{tag}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_state.py"), "run", "--task", t, "--arm", a,
                   "--seed", str(s), "--updates", str(updates)]
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log,
                         (t, a, s)))
        time.sleep(5)
        for item in list(live):
            p, log, name = item
            if p.poll() is not None:
                log.close()
                live.remove(item)
                bad += p.returncode != 0
                print(f"{time.strftime('%H:%M:%S')} ended rc={p.returncode} {name}; {len(todo)} waiting, "
                      f"{len(live)} running", flush=True)
    print(f"{time.strftime('%H:%M:%S')} all ended; {bad} with a non-zero return code", flush=True)


# ------------------------------------------------------------------------------------ the digest and the marks
def digest(updates=UPDATES):
    tag = "" if updates == UPDATES else f"_u{updates}"
    res = {}
    for t in TASKS:
        for a in ARMS:
            for s in SEEDS:
                p = OUT / f"{t}_{a}_s{s}{tag}.json"
                if p.exists():
                    res[(t, a, s)] = json.loads(p.read_text())
    lines = ["CS1 (circuit_state.py; pass_marks_cs1_circuit_state.txt): can the circuit keep real state by itself?",
             f"Per cent of beats with the right state, by band of beats, on {B_TEST} fresh streams of {T_TEST} beats "
             f"(bench seed {BENCH_SEED}).",
             f"Practice: {updates} updates of {B_TRAIN} streams of {T_TRAIN} beats. 'cut': LF tested with its loop "
             "cut, beats 129-256. Loss: last 100 updates.",
             "",
             "task    arm seed updates trainable   1-32  33-64 65-128 129-256     cut    loss s/update"]
    for (t, a, s), r in res.items():
        b = r["bands"]
        cut = f"{r['bands_cut'][FAR]:7.2f}" if "bands_cut" in r else "      -"
        lines.append(f"{t:7s} {a:3s} {s:4d} {r['updates']:7d} {r['trainable']:9,d} {b['1-32']:6.2f} {b['33-64']:6.2f} "
                     f"{b['65-128']:6.2f} {b[FAR]:7.2f} {cut} {r['log'][-1]['loss']:7.4f} "
                     f"{r['seconds'] / r['updates']:8.3f}")
    far = lambda t, a: [res[(t, a, s)]["bands"][FAR] for s in SEEDS if (t, a, s) in res]  # noqa: E731
    full = lambda t, a: len(far(t, a)) == len(SEEDS)  # noqa: E731
    lines += ["", f"MARKS at {updates} updates (each on every one of seeds 1-3; FAR is beats 129-256)"]
    judged = []
    for t in TASKS:
        if not full(t, "G"):
            lines.append(f"  V   {t:7s} G FAR {far(t, 'G')}: not all seeds in")
            continue
        ok = all(x >= 90.0 for x in far(t, "G"))
        judged += [t] if ok else []
        lines.append(f"  V   {t:7s} G FAR {far(t, 'G')}: {'PASS' if ok else 'FAIL (task not judged)'}")
    if full("LATEST", "L"):
        ok = all(x >= 90.0 for x in far("LATEST", "L"))
        lines.append(f"  C   LATEST  L FAR {far('LATEST', 'L')}: {'PASS' if ok else 'FAIL'}"
                     + ("" if "LATEST" in judged else " (V failed on LATEST)"))
    hs, fs = [], []
    for t in ("TOGGLE", "COUNT3", "SHELL"):
        if full(t, "L"):
            ok = all(x < CHANCE[t] + 15.0 for x in far(t, "L"))
            hs.append(ok if t in judged else None)
            lines.append(f"  H   {t:7s} L FAR {far(t, 'L')} against chance {CHANCE[t]:.1f} + 15: "
                         f"{'PASS (the limit is real)' if ok else 'FAIL (L kept this state)'}"
                         + ("" if t in judged else " (not judged: V failed)"))
    for t in ("TOGGLE", "COUNT3", "SHELL", "LATEST"):
        if full(t, "LF"):
            ok = all(x >= 90.0 for x in far(t, "LF"))
            fs.append(ok if t in judged else None)
            lines.append(f"  F   {t:7s} LF FAR {far(t, 'LF')}: {'PASS' if ok else 'FAIL'}"
                         + ("" if t in judged else " (not judged: V failed)"))
    def word(v, n):
        seen = [x for x in v if x is not None]
        if len(v) < n:
            return "not all in"
        if not seen:
            return "not judged"
        return ("PASS" if all(seen) else "FAIL") + ("" if len(seen) == n else f" on the {len(seen)} tasks judged")

    lines.append(f"  H overall: {word(hs, 3)}      F overall: {word(fs, 4)}")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"digest{tag}.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    print(f"K_MAX {K_MAX}, V_S {ly.V_S}, beat {S_SUB} x {DT_SUB * 1000:.0f} ms", flush=True)
    # 1. the streams: states against an independent step-by-step automaton, and how the classes are spread
    rng = np.random.default_rng(5)
    for t in TASKS:
        X, y, sym = streams(t, 50, 300, rng)
        nA, bad = len(ACTIONS[t]), 0
        for b in range(50):
            s = 0
            for i in range(300):
                a = int(sym[b, i])
                if a < nA:
                    if t == "LATEST":
                        s = a + 1
                    elif t == "TOGGLE":
                        s = 1 - s
                    elif t == "COUNT3":
                        s = (s + 1) % 3
                    else:
                        pair = ((0, 1), (1, 2), (0, 2))[a]
                        s = pair[1] if s == pair[0] else pair[0] if s == pair[1] else s
                bad += s != y[b, i]
        share = np.bincount(y[:, 150:].ravel(), minlength=CLASSES[t]) / y[:, 150:].size
        one_hot = (X.sum(-1) == 1).all() and (X.argmax(-1) == sym).all()
        act = (sym < nA).mean()
        say(f"1. {t}: states follow the rule, one lane on a beat", bad == 0 and one_hot,
            f"actions on {100 * act:.1f}% of beats; late-beat share of each state {np.round(share, 3).tolist()}")
    # 2. sizes
    for t in TASKS:
        sz = sizes(t)
        n = {a: make(t, a, 1, sz[a]).trainable() for a in ARMS}
        spread = max(n.values()) / min(n.values()) - 1.0
        say(f"2. {t}: trainable counts within 10%", spread <= 0.10,
            f"G {n['G']:,} (hidden {sz['G']}), L {n['L']:,} (width {sz['L']}), LF {n['LF']:,} (width {sz['LF']})")
    # 3. the loop is the only difference: L cannot see the register; LF can; LF with its loop cut is L
    t = "SHELL"
    X = torch.from_numpy(streams(t, 8, 12, rng)[0])
    with torch.no_grad():
        L, LF = make(t, "L", 3, W), make(t, "LF", 3, W)
        base_L, base_LF = L(X), LF(X)
        noise = torch.rand(8, 12, RC)
        L.reg_override, LF.reg_override = noise, noise
        moved_L = (L(X) - base_L).abs().max().item()
        moved_LF = (LF(X) - base_LF).abs().max().item()
        L.reg_override, LF.reg_override = None, None
        LF.cut = True
        same = (LF(X) - base_L).abs().max().item()
        LF.cut = False
        loop_use = (base_LF - base_L).abs().max().item()
    say("3a. L's output does not move when the register is filled with noise", moved_L == 0.0, f"moved {moved_L:.1e}")
    say("3b. LF's output does move", moved_LF > 1e-6, f"moved {moved_LF:.1e}")
    say("3c. LF with its loop cut equals L of the same width and seed", same < 1e-6, f"largest gap {same:.1e}")
    say("3d. with the loop on, LF differs from L from the start", loop_use > 1e-6, f"largest gap {loop_use:.1e}")
    # 4. one update of each arm: finite loss, and the gradient reaches the loop's links only in LF
    for arm in ARMS:
        net = make(t, arm, 2)
        Xb, yb, _ = streams(t, 16, 16, rng)
        loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, CLASSES[t]), torch.from_numpy(yb).reshape(-1))
        loss.backward()
        fin = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        note = f"loss {loss.item():.4f} (chance {math.log(CLASSES[t]):.4f})"
        if arm != "G":
            g = 0.0
            for layer in net.layers:
                d_in = layer.d_in
                g += layer.w_up.grad[:, d_in - RC:d_in].abs().sum().item()
                g += layer.w_up.grad[:, 2 * d_in - RC:].abs().sum().item()
            note += f"; gradient on the loop's links {g:.2e}"
            fin = fin and ((g > 0) if arm == "LF" else (g == 0.0))
        say(f"4. {arm}: one update is finite" + ("" if arm == "G" else " and the loop's links are " +
                                                  ("live" if arm == "LF" else "dead")), fin, note)
    # 5. the same streams for every arm in the test, and a new stream each time in practice
    a1 = streams("TOGGLE", 4, 20, np.random.default_rng([BENCH_SEED, 99, TASKS.index("TOGGLE")]))[2]
    a2 = streams("TOGGLE", 4, 20, np.random.default_rng([BENCH_SEED, 99, TASKS.index("TOGGLE")]))[2]
    say("5. the bench streams repeat exactly", (a1 == a2).all())
    # 6. timing (scores nothing)
    torch.set_num_threads(1)
    for arm in ARMS:
        net = make("SHELL", arm, 1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-9)
        t0 = time.perf_counter()
        for _ in range(2):
            Xb, yb, _ = streams("SHELL", B_TRAIN, T_TRAIN, rng)
            loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        dt = (time.perf_counter() - t0) / 2
        t0 = time.perf_counter()
        with torch.no_grad():
            net(torch.from_numpy(streams("SHELL", B_TEST, T_TEST, rng)[0]))
        print(f"  timing {arm}: {dt:.2f} s an update on one thread ({dt * UPDATES / 60:.0f} min for {UPDATES}); "
              f"the test takes {time.perf_counter() - t0:.1f} s", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.task, a.arm, a.seed, a.updates)
    elif a.cmd == "all":
        run_all(a.jobs, a.updates)
        digest(a.updates)
    else:
        digest(a.updates)


if __name__ == "__main__":
    main()
