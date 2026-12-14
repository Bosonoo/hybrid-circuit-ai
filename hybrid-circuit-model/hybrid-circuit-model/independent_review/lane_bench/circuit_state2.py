"""CS2: why did the inner loop miss the cups game? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs2_loop_and_cups.txt (2:13 am Sydney time).

CS1 (circuit_state.py) found that an inner loop lets the layered circuit keep a flipping bit and a count round three,
and that the same loop did not learn the cups game (SHELL). Three suspects, one arm each:
  LF with three times the practice      too little practice
  LS  LF plus two-switch links into C   "this symbol AND this state" takes two stages of cells; a link made of two
                                        switches in series, one worked by a lane and one by a register cell, does it
                                        in one
  LA  LF with the answer in the loop    nothing teaches the loop what to carry; here the register also keeps the
                                        circuit's own last answer
The tasks, the streams, the practice and the test are CS1's own code. G and LF are CS1's own classes and CS1's own
practice loop. Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u circuit_state2.py check
  python -I -B -u circuit_state2.py run --task SHELL --arm G|LF|LS|LA --seed 1 --updates 2000
  python -I -B -u circuit_state2.py all [--jobs 24]         every planned run that has no result file yet
  python -I -B -u circuit_state2.py extra --arm LS|LF       rules 2 and 3: that arm with 6,000 updates on the other tasks
  python -I -B -u circuit_state2.py digest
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
import layered as ly  # noqa: E402
from model.gpu_circuit import _logit  # noqa: E402

OUT = HERE / "results" / "circuit_state2"
CS1_OUT = HERE / "results" / "circuit_state"
ARMS = ("G", "LF", "LS", "LA")
SEEDS = cs.SEEDS
SHORT, LONG = 2000, 6000
OTHERS = ("LATEST", "TOGGLE", "COUNT3")
RC, FAR = cs.RC, cs.FAR


def plan():
    """The 34 registered runs, the long ones first."""
    runs = [("SHELL", "LF", s, LONG) for s in SEEDS]                                    # P
    runs += [("SHELL", "LS", s, LONG) for s in SEEDS]                                   # SL
    runs += [("SHELL", "LF", 1, SHORT)]                                                 # R
    runs += [("SHELL", "LS", s, SHORT) for s in SEEDS]                                  # S
    runs += [("SHELL", "LA", s, SHORT) for s in SEEDS]                                  # A
    runs += [(t, a, s, SHORT) for a in ("LS", "LA") for t in OTHERS for s in SEEDS]     # KS, KA
    runs += [("SHELL", "G", s, LONG) for s in SEEDS]
    return runs


def extra_plan(arm):
    """Rules 2 and 3 of the pass marks: the long arm on the other three tasks."""
    return [(t, arm, s, LONG) for t in OTHERS for s in SEEDS]


def name(task, arm, seed, updates):
    return f"{task}_{arm}_s{seed}_u{updates}"


# ------------------------------------------------------------------------------------ the two new arms
def _coeffs2(P, width, s_mid, up_x, dn_x):
    """circuit_state._coeffs with extra pull-up and pull-down conductance (the two-switch links)."""
    Wm, g_bias, g_leak, C = P
    G = s_mid @ Wm.T
    up = G[..., :width] + g_bias + up_x
    tot = (up + G[..., width:] + g_leak + dn_x).clamp_min(1e-12)
    log_a = -tot * (cs.DT_SUB / C)
    return torch.exp(log_a), (-torch.expm1(log_a)) * (up * ly.V_S) / tot


def series(g, h):
    """Two equal switches in series, the first open by g and the second by h (each 0..1), in units of the pair's
    conductance with both fully on: 2gh / (g + h). g: (B, lanes), h: (B, register gates) -> (B, lanes * gates)."""
    g, h = g[:, :, None], h[:, None, :]
    return (2.0 * g * h / (g + h + 1e-6)).reshape(g.shape[0], -1)


class LoopCircuit(nn.Module):
    """circuit_state.StateCircuit with its loop on, written out again so that two things can be added:
      two_switch  links into C made of two switches in series, one worked by a lane, one by a register cell (LS)
      answer      the register also keeps the output cells' voltages at the end of the beat (LA)
    With neither, this is LF value for value (selftest 1). The additions draw their starting values from generators of
    their own, so LS starts as LF plus its links (selftest 2)."""

    def __init__(self, task, seed, width, two_switch=False, answer=False):
        super().__init__()
        torch.manual_seed(seed)
        dev = torch.device("cpu")
        NC, K = cs.lanes_of(task), cs.CLASSES[task]
        self.NC, self.K, self.two_switch, self.answer = NC, K, two_switch, answer
        self.cut, self.reg_override, self.ans_override = False, None, None
        self.RX = RC + (K if answer else 0)                  # register cells in all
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
            self.layers.append(ly.ConductanceLayer(d + self.RX, w, 2, seed + 1 + k, dev, **kw))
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
        # ---- the additions
        if answer:
            a, b = ly._init_node_gates(K, 2, seed * 31 + 120, dev)
            self.gate_ao, self.gate_bo = nn.Parameter(a), nn.Parameter(b)
        if two_switch:
            gen2 = torch.Generator().manual_seed(seed * 59 + 11)
            w0 = _logit(min(max(1.0 / (0.3 * 2 * RC), 1e-5), 0.5))     # layered.py's fan-in rule, 16 register cells
            self.s_up = nn.Parameter(w0 + 0.5 * torch.randn(RC, NC * 2 * RC, generator=gen2))
            self.s_dn = nn.Parameter(w0 + 0.5 * torch.randn(RC, NC * 2 * RC, generator=gen2))

    def _scale_init(self, layer, gen):
        """circuit_state.StateCircuit._scale_init, unchanged."""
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
        a, b, n = self.gate_a[k].float(), self.gate_b[k].float(), m.shape[-1]
        return torch.sigmoid(a[:n] * m + b[:n]), torch.sigmoid(a[n:] * m + b[n:])

    def forward(self, X):
        """X: (B, T, lanes). Returns the logits after every beat, (B, T, classes)."""
        B, T, NC = X.shape
        P = [layer.physical() for layer in self.layers]
        Pout = self.Lout.physical()
        C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(self.c_in.float())
        g_in = torch.sigmoid(self.w_leak_in.float())
        a_in = torch.exp(-g_in * (cs.DT_SUB / C_in))
        b_in = (1.0 - a_in) / g_in.clamp_min(1e-12)
        k_in = (cs.K_MAX * torch.sigmoid(self.in_gain)).float()
        v_in = torch.zeros(B, NC)
        vs = [torch.full((B, w), 0.5) for w in self.widths]
        vo = torch.full((B, self.K), 0.5)
        zeros = torch.zeros(B, NC)
        reg, ans, beta, top, outs = vs[-1], vo, self.beta.float(), len(self.widths), []
        if self.two_switch:
            Ku, Kd = torch.sigmoid(self.s_up.float()), torch.sigmoid(self.s_dn.float())
        for t in range(T):
            I = X[:, t].float() * k_in
            if self.reg_override is not None:
                reg = self.reg_override[:, t]
            if self.ans_override is not None:
                ans = self.ans_override[:, t]
            rr, rf = self._gates(top, reg)                   # C's register through its two gates, fixed for the beat
            h = torch.cat([rr, rf], -1)
            if self.answer:
                n, ao, bo = self.K, self.gate_ao.float(), self.gate_bo.float()
                rr = torch.cat([rr, torch.sigmoid(ao[:n] * ans + bo[:n])], -1)
                rf = torch.cat([rf, torch.sigmoid(ao[n:] * ans + bo[n:])], -1)
            if self.cut:
                rr, rf, h = torch.zeros_like(rr), torch.zeros_like(rf), torch.zeros_like(h)
            for _ in range(cs.S_SUB):
                v_new = a_in * v_in + b_in * I
                g0 = self._gates(0, 0.5 * (v_in + v_new))[0]
                r, f = [g0], [zeros]
                v_in = v_new
                for k, layer in enumerate(self.layers):
                    s_mid = torch.cat(r + [rr] + f + [rf], -1)
                    if self.two_switch and k == top - 1:
                        pair = series(g0, h)
                        a, b = _coeffs2(P[k], layer.width, s_mid, pair @ Ku.T, pair @ Kd.T)
                    else:
                        a, b = cs._coeffs(P[k], layer.width, s_mid)
                    v_new = a * vs[k] + b
                    rk, fk = self._gates(k + 1, 0.5 * (vs[k] + v_new))
                    r.append(rk)
                    f.append(fk)
                    vs[k] = v_new
                a, b = cs._coeffs(Pout, self.K, torch.cat(r + f, -1))
                vo = a * vo + b
            reg, ans = vs[-1], vo
            outs.append(beta * vo)
        return torch.stack(outs, 1)


def make(task, arm, seed):
    if arm in ("G", "LF"):
        return cs.make(task, arm, seed)                      # CS1's own classes and sizes
    return LoopCircuit(task, seed, cs.W, two_switch=(arm == "LS"), answer=(arm == "LA"))


# ------------------------------------------------------------------------------------ practice
def train_copy(task, arm, seed, updates, B=cs.B_TRAIN, T=cs.T_TRAIN, quiet=False, maker=make):
    """circuit_state.train, line for line, with the network made by `maker` (selftest 5 shows the copy is exact)."""
    torch.manual_seed(seed)
    net = maker(task, arm, seed)
    lr0 = 1e-3 if arm == "G" else 0.02
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    rng = np.random.default_rng([seed, 31, cs.TASKS.index(task)])
    K = cs.CLASSES[task]
    if not quiet:
        print(f"circuit_state2 {task} {arm} s{seed}: {net.trainable():,} trainable, {cs.lanes_of(task)} lanes, "
              f"{K} classes; {updates} updates of {B} streams x {T} beats, lr {lr0}", flush=True)
    log, recent, t0 = [], [], time.perf_counter()
    for u in range(updates):
        X, y, _ = cs.streams(task, B, T, rng)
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


def train(task, arm, seed, updates):
    if arm in ("G", "LF"):
        return cs.train(task, arm, seed, updates)            # CS1's own practice loop
    return train_copy(task, arm, seed, updates)


def run(task, arm, seed, updates):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    net, log, seconds = train(task, arm, seed, updates)
    res = dict(task=task, arm=arm, seed=seed, updates=updates, trainable=net.trainable(), bands=cs.bench(net, task),
               log=log, seconds=seconds)
    if arm != "G":
        res["bands_cut"] = cs.bench(net, task, cut=True)
    (OUT / f"{name(task, arm, seed, updates)}.json").write_text(json.dumps(res, indent=1))
    print(f"[{task} {arm} s{seed} u{updates}] bands {res['bands']}"
          + (f" loop cut {res['bands_cut']}" if arm != "G" else ""), flush=True)


def run_many(runs, jobs):
    """Every listed run that has no result file yet, as separate one-thread processes, `jobs` at a time."""
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo = [r for r in runs if not (OUT / f"{name(*r)}.json").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live, bad = [], 0
    while todo or live:
        while todo and len(live) < jobs:
            t, a, s, u = todo.pop(0)
            log = open(OUT / "logs" / f"{name(t, a, s, u)}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_state2.py"), "run", "--task", t, "--arm", a,
                   "--seed", str(s), "--updates", str(u)]
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log,
                         (t, a, s, u)))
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
def first_under(log, level=0.05):
    for row in log:
        if row["loss"] < level:
            return row["update"]
    return None


def digest():
    res = {}
    for p in sorted(OUT.glob("*_u*.json")):
        r = json.loads(p.read_text())
        res[(r["task"], r["arm"], r["seed"], r["updates"])] = r
    order = plan() + extra_plan("LS") + extra_plan("LF")
    lines = ["CS2 (circuit_state2.py; pass_marks_cs2_loop_and_cups.txt): why did the inner loop miss the cups game?",
             f"Per cent of beats with the right state, by band of beats, on {cs.B_TEST} fresh streams of {cs.T_TEST} "
             f"beats (bench seed {cs.BENCH_SEED}).",
             f"Practice: updates of {cs.B_TRAIN} streams of {cs.T_TRAIN} beats. 'cut': tested with the loop cut, beats "
             "129-256. Loss: last 100 updates.",
             "'<0.05 at': the first update at which the mean loss of 100 updates is under 0.05.",
             "",
             "task    arm seed updates trainable   1-32  33-64 65-128 129-256     cut    loss <0.05 at s/update"]
    for key in order:
        if key not in res:
            continue
        r = res[key]
        t, a, s, u = key
        b = r["bands"]
        cut = f"{r['bands_cut'][FAR]:7.2f}" if "bands_cut" in r else "      -"
        fu = first_under(r["log"])
        lines.append(f"{t:7s} {a:3s} {s:4d} {u:7d} {r['trainable']:9,d} {b['1-32']:6.2f} {b['33-64']:6.2f} "
                     f"{b['65-128']:6.2f} {b[FAR]:7.2f} {cut} {r['log'][-1]['loss']:7.4f} "
                     f"{(str(fu) if fu else '-'):>8s} {r['seconds'] / u:8.3f}")
    far = lambda t, a, u: [res[(t, a, s, u)]["bands"][FAR] for s in SEEDS if (t, a, s, u) in res]  # noqa: E731

    def mark(t, a, u):
        v = far(t, a, u)
        if len(v) < len(SEEDS):
            return None, v
        return all(x >= 90.0 for x in v), v

    word = lambda ok: "not all seeds in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    lines += ["", "MARKS (each on every seed it names; FAR is beats 129-256; pass is at least 90%)"]
    # R: the repeat of CS1's run
    old, new = CS1_OUT / "SHELL_LF_s1.json", res.get(("SHELL", "LF", 1, SHORT))
    if new is None:
        r_ok = None
        lines.append("  R   the repeat of CS1's SHELL LF seed 1 has not ended")
    elif not old.exists():
        r_ok = None
        lines.append(f"  R   CS1's result file is not on this machine; the repeat gave bands {new['bands']}, last loss "
                     f"{new['log'][-1]['loss']}")
    else:
        o = json.loads(old.read_text())
        r_ok = o["bands"] == new["bands"] and o["log"][-1]["loss"] == new["log"][-1]["loss"]
        whole = o["log"] == new["log"] and o.get("bands_cut") == new.get("bands_cut")
        lines.append(f"  R   repeat of CS1's SHELL LF seed 1: bands {new['bands']} against {o['bands']}; last loss "
                     f"{new['log'][-1]['loss']} against {o['log'][-1]['loss']}: {'PASS' if r_ok else 'FAIL'}"
                     + (" (the whole loss curve and the loop-cut scores are equal too)" if r_ok and whole else ""))
    p_ok, v = mark("SHELL", "LF", LONG)
    lines.append(f"  P   SHELL LF {LONG} updates, FAR {v}: {word(p_ok)}")
    s_ok, v = mark("SHELL", "LS", SHORT)
    lines.append(f"  S   SHELL LS {SHORT} updates, FAR {v}: {word(s_ok)}")
    sl_ok, v = mark("SHELL", "LS", LONG)
    lines.append(f"  SL  SHELL LS {LONG} updates, FAR {v}: {word(sl_ok)}")
    a_ok, v = mark("SHELL", "LA", SHORT)
    lines.append(f"  A   SHELL LA {SHORT} updates, FAR {v}: {word(a_ok)}")
    keeps = {}
    for arm, u, label in (("LS", SHORT, "KS"), ("LA", SHORT, "KA"), ("LS", LONG, "rule 2"), ("LF", LONG, "rule 3")):
        oks = []
        for t in OTHERS:
            ok, v = mark(t, arm, u)
            if v:
                lines.append(f"  {label:6s} {t:7s} {arm} {u} updates, FAR {v}: {word(ok)}")
            oks.append(ok)
        if any(o is not None for o in oks):
            keeps[label] = None if any(o is None for o in oks) else all(oks)
            lines.append(f"  {label} overall: {word(keeps[label])}")
    v = far("SHELL", "G", LONG)
    lines.append(f"  reported: SHELL G {LONG} updates, FAR {v}")
    if r_ok is False:
        lines.append("  R failed: nothing else is judged until the difference is found.")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def hand_set_cups(seed=1):
    """An LS whose only working parts are set by hand: the cups game's whole next-state table sits in the two-switch
    links of three C cells, and each output cell follows one of them. It shows that the links can do the job in one
    stage, and that lane j with register gate r is column j * 32 + r. It is never trained and never scored as an arm."""
    net = LoopCircuit("SHELL", seed, cs.W, two_switch=True)
    NC, top = net.NC, len(net.widths)
    C, big = net.layers[-1], 30.0
    nxt = lambda j, c: int(cs.SWAP[j, c]) if j < 3 else c  # noqa: E731
    with torch.no_grad():
        for i in range(3):
            C.w_up[i], C.w_dn[i], C.w_bias[i], C.w_leak[i], C.c[i] = -big, -big, -big, -big, -big
            net.s_up[i], net.s_dn[i] = -big, -big
            for j in range(NC):
                for c in range(3):
                    (net.s_up if nxt(j, c) == i else net.s_dn)[i, j * 2 * RC + c] = big
            thr = 0.45 if i == 0 else 0.55                   # at rest (0.5 V) cup 1 reads on and the others off
            net.gate_a[top][i], net.gate_b[top][i] = 40.0, -40.0 * thr
            net.gate_a[top][RC + i], net.gate_b[top][RC + i] = -40.0, 40.0 * 0.5
            o, d = net.Lout, net.Lout.d_in
            o.w_up[i], o.w_dn[i], o.w_bias[i], o.w_leak[i], o.c[i] = -big, -big, -big, -big, -big
            o.w_up[i, d - RC + i] = big                      # the rising gate of C's cell i
            o.w_dn[i, 2 * d - RC + i] = big                  # its falling gate
    return net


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
    # 1. with nothing added, LoopCircuit is CS1's LF value for value
    old, new = cs.make(t, "LF", 3), LoopCircuit(t, 3, cs.W)
    po, pn = dict(old.named_parameters()), dict(new.named_parameters())
    same_p = po.keys() == pn.keys() and all(torch.equal(po[k], pn[k]) for k in po)
    with torch.no_grad():
        gap = (old(X) - new(X)).abs().max().item()
        old.cut = new.cut = True
        gap_cut = (old(X) - new(X)).abs().max().item()
        old.cut = new.cut = False
    say("1. LoopCircuit with nothing added is CS1's LF: same starting values, same outputs, loop on and cut",
        same_p and gap == 0.0 and gap_cut == 0.0, f"largest gaps {gap:.1e}, {gap_cut:.1e}")
    # 2. LS starts as LF plus its links; the links carry something; cut, LS is LF cut
    ls = make(t, "LS", 3)
    pl = dict(ls.named_parameters())
    shared = all(torch.equal(po[k], pl[k]) for k in po) and set(pl) - set(po) == {"s_up", "s_dn"}
    with torch.no_grad():
        moved = (ls(X) - old(X)).abs().max().item()
        ls.cut = old.cut = True
        gap_cut = (ls(X) - old(X)).abs().max().item()
        ls.cut = old.cut = False
        k0 = torch.sigmoid(ls.s_up).mean().item()
    say("2a. LS starts as LF plus the two-switch links", shared,
        f"{ls.s_up.numel() + ls.s_dn.numel():,} links, mean starting conductance {k0:.3f}")
    say("2b. the links change the output from the start", moved > 1e-6, f"moved {moved:.1e}")
    say("2c. with the loop cut the links carry nothing: LS equals LF", gap_cut == 0.0, f"largest gap {gap_cut:.1e}")
    g = torch.tensor([[1.0, 0.0, 1.0, 0.5]])
    hh = torch.tensor([[1.0]])
    hz = torch.tensor([[0.0]])
    say("2d. two switches in series: 1 with both on, 0 with either off, 2/3 with one half on",
        torch.allclose(series(g, hh), torch.tensor([[1.0, 0.0, 1.0, 2 / 3]]), atol=1e-5)
        and series(g, hz).abs().max().item() == 0.0)
    # 3. LA: the answer register is read by every layer, and only when the loop is on
    la = make(t, "LA", 3)
    with torch.no_grad():
        base = la(X)
        la.ans_override = torch.rand(8, 12, la.K)
        moved = (la(X) - base).abs().max().item()
        la.cut = True
        cut1 = la(X)
        la.ans_override = torch.rand(8, 12, la.K)
        moved_cut = (la(X) - cut1).abs().max().item()
        la.cut, la.ans_override = False, None
    widths_ok = all(layer.d_in == d + RC + la.K for layer, d in
                    zip(la.layers, [la.NC + cs.W * k for k in range(5)]))
    say("3. LA: filling the answer register with noise moves the output; with the loop cut it does not",
        moved > 1e-6 and moved_cut == 0.0 and widths_ok, f"moved {moved:.1e}, cut {moved_cut:.1e}")
    # 4. a hand-set LS plays the cups game in one stage
    hs = hand_set_cups()
    b = cs.bench(hs, t)
    bc = cs.bench(hs, t, cut=True)
    say("4. a hand-set LS (the table in the two-switch links, nothing trained) plays the cups game",
        min(b.values()) == 100.0 and bc[FAR] < 50.0, f"bands {b}; loop cut {bc[FAR]}")
    # 5. the copied practice loop is CS1's
    n1, _, _ = cs.train(t, "LF", 2, 3, quiet=True)
    n2, _, _ = train_copy(t, "LF", 2, 3, quiet=True, maker=lambda task, arm, seed: cs.make(task, arm, seed))
    p1, p2 = dict(n1.named_parameters()), dict(n2.named_parameters())
    say("5. three updates by the copied practice loop leave the same values as CS1's own loop",
        all(torch.equal(p1[k], p2[k]) for k in p1))
    # 6. one update of each new arm: finite, and the gradient reaches the new parts
    for arm in ("LS", "LA"):
        net = make(t, arm, 2)
        Xb, yb, _ = cs.streams(t, 16, 16, rng)
        loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
        loss.backward()
        fin = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        if arm == "LS":
            gnew = net.s_up.grad.abs().sum().item() + net.s_dn.grad.abs().sum().item()
        else:
            gnew = net.gate_ao.grad.abs().sum().item()
            for layer in net.layers:
                d_in = layer.d_in
                gnew += layer.w_up.grad[:, d_in - net.K:d_in].abs().sum().item()
        say(f"6. {arm}: one update is finite and reaches the new parts", fin and gnew > 0,
            f"loss {loss.item():.4f} (chance {math.log(3):.4f}); gradient on the new parts {gnew:.2e}")
    # 7. sizes
    for task in cs.TASKS:
        n = {a: make(task, a, 1).trainable() for a in ARMS}
        spread = max(n.values()) / min(n.values()) - 1.0
        say(f"7. {task}: trainable counts within 10%", spread <= 0.10,
            ", ".join(f"{a} {v:,}" for a, v in n.items()))
    # 8. the plan
    runs = plan()
    say("8. 34 planned runs, none twice", len(runs) == 34 and len(set(runs)) == 34,
        f"{sum(a != 'G' for _, a, _, _ in runs)} circuit runs, {sum(u == LONG and a != 'G' for _, a, _, u in runs)} "
        "of them long")
    # 9. timing (scores nothing)
    torch.set_num_threads(1)
    for arm in ("LF", "LS", "LA"):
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
        print(f"  timing {arm}: {dt:.2f} s an update on one thread ({dt * SHORT / 60:.0f} min for {SHORT}, "
              f"{dt * LONG / 60:.0f} min for {LONG})", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "extra", "digest"])
    ap.add_argument("--task", choices=cs.TASKS)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=SHORT)
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.task, a.arm, a.seed, a.updates)
    elif a.cmd == "all":
        run_many(plan(), a.jobs)
        digest()
    elif a.cmd == "extra":
        if a.arm not in ("LS", "LF"):
            sys.exit("extra needs --arm LS or --arm LF")
        run_many(extra_plan(a.arm), a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
