"""CS2i: the tied link: its other jobs, the seed that fades, and the tie or the sharpness (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs2i_tied_link_jobs_and_fading.txt (5:21 am
Sydney time).

Part A is CS2h's 18 runs, made and run by circuit_state2h.py's own code (CS2h itself was not run: its condition was
not met). Part B is new:
  KX   CS2g's K3 on the cups, the same 6,000 updates from rest ('before'). Then two copies of that one network each
       get 2,000 more updates at a rate of 0.002: 'carry' in a continuing stream (the circuit is not put back to rest
       between updates), and 'rest' from rest as before (the control).
Processors only. A KX run keeps its network after the 6,000 updates outside the repository.

usage (from lane_bench/):
  python -I -B -u circuit_state2i.py check
  python -I -B -u circuit_state2i.py run --arm KX|T1|T2|K3 --task SHELL|LATEST|TOGGLE|COUNT3|PLAN --seed 1
  python -I -B -u circuit_state2i.py all [--jobs 24]
  python -I -B -u circuit_state2i.py digest
"""
import argparse
import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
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
import circuit_state2g as c2g  # noqa: E402
import circuit_state2h as h  # noqa: E402

OUT = HERE / "results" / "circuit_state2i"
h.OUT = OUT                                                  # Part A's runs and their table go to this folder
NETS = Path.home() / "Documents" / "data" / "state"          # trained networks, outside the repository
MARKS = "pass_marks_cs2i_tied_link_jobs_and_fading.txt"
CUPS, FAR = h.CUPS, cs.FAR
SEEDS, MORE = cs.SEEDS, (4, 5, 6)
LONG, SPELL, LR_SPELL = 6000, 2000, 0.002
KEEP, MAX_AGE, OLD = 0.75, 16, 4                             # carried on 3 times in 4; 16 updates at most; 'old' from 4
B_TRAIN, T_TRAIN = cs.B_TRAIN, cs.T_TRAIN
RUNS = [("KX", CUPS, s) for s in SEEDS + MORE] + list(h.RUNS)
CS2G = {1: 100.0, 2: 100.0, 3: 48.34}                        # K3 on beats 129-256 in CS2g's digest
KINDS = ("carry", "rest")


# ------------------------------------------------------------------------------------ a forward pass that can go on
def forward_from(net, X, state=None):
    """circuit_state.StateCircuit.forward with the circuit's state taken as an argument and handed back. The same
    arithmetic in the same order, so from rest it gives forward's answers (selftest 1). state: the lane followers,
    each layer's cell voltages and the output voltages at the end of the beat before; None is rest."""
    B, T, NC = X.shape
    P = [layer.physical() for layer in net.layers]
    Pout = net.Lout.physical()
    C_in = 0.002 + (0.5 - 0.002) * torch.sigmoid(net.c_in.float())
    g_in = torch.sigmoid(net.w_leak_in.float())
    a_in = torch.exp(-g_in * (cs.DT_SUB / C_in))
    b_in = (1.0 - a_in) / g_in.clamp_min(1e-12)
    k_in = (cs.K_MAX * torch.sigmoid(net.in_gain)).float()
    v_in, vs, vo = c2c._rest(net, B) if state is None else state
    vs = list(vs)
    zeros = torch.zeros(B, NC)
    reg, beta, top, outs = vs[-1], net.beta.float(), len(net.widths), []
    for t in range(T):
        I = X[:, t].float() * k_in
        rr, rf = net._gates(top, reg)                        # the register's two gates, fixed for the beat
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
        reg = vs[-1]
        outs.append(beta * vo)
    return torch.stack(outs, 1), (v_in, vs, vo)


class Carried:
    """B streams that run on from one update to the next. At each update a stream is carried on with a chance of
    `keep`, or replaced by a fresh stream from rest; none runs longer than `max_age` updates. `state` is where the
    circuit starts the next update: the voltages it ended the last one with, or rest for a fresh stream."""

    def __init__(self, net, rng, B=B_TRAIN, T=T_TRAIN, keep=KEEP, max_age=MAX_AGE):
        self.net, self.rng, self.B, self.T, self.keep, self.max_age = net, rng, B, T, keep, max_age
        self.X = self.y = None
        self.age = np.full(B, max_age)                       # so every stream is fresh at the first update
        self.state = c2c._rest(net, B)

    def next(self):
        """The next T beats of every stream, their answers, and each stream's age in updates (0 is fresh)."""
        new = (self.age >= self.max_age) | (self.rng.random(self.B) >= self.keep)
        n = int(new.sum())
        if n:
            Xn, yn, _ = cs.streams(CUPS, n, self.T * self.max_age, self.rng)
            if self.X is None:
                self.X, self.y = Xn.copy(), yn.copy()        # the first update: every stream is new
            else:
                self.X[new], self.y[new] = Xn, yn
            self.age[new] = 0
            idx = torch.from_numpy(np.flatnonzero(new))
            v_in, vs, vo = c2c._rest(self.net, n)
            s_in, s_vs, s_vo = self.state
            s_in[idx] = v_in
            for k in range(len(s_vs)):
                s_vs[k][idx] = vs[k]
            s_vo[idx] = vo
        take = (self.age * self.T)[:, None] + np.arange(self.T)[None, :]
        rows = np.arange(self.B)[:, None]
        X, y, age = self.X[rows, take], self.y[rows, take], self.age.copy()
        self.age += 1
        return X, y, age

    def keep_state(self, state):
        v_in, vs, vo = state
        self.state = (v_in.detach().clone(), [v.detach().clone() for v in vs], vo.detach().clone())


def spell(net, seed, kind, updates=SPELL, quiet=False):
    """`updates` more updates at a rate of LR_SPELL, held there, with a new Adam. 'rest': CS1's practice as before,
    every stream from rest. 'carry': the same streams and beats an update, in a continuing stream; no learning
    signal is passed back across the join between two updates. Returns the log and the seconds it took."""
    opt = torch.optim.Adam(net.parameters(), lr=LR_SPELL)
    rng = np.random.default_rng([seed, 41, cs.TASKS.index(CUPS)])
    K = cs.CLASSES[CUPS]
    feed = Carried(net, rng) if kind == "carry" else None
    log, recent, old, t0 = [], [], [], time.perf_counter()
    for u in range(updates):
        if feed is None:
            X, y, _ = cs.streams(CUPS, B_TRAIN, T_TRAIN, rng)
            X, y = torch.from_numpy(X), torch.from_numpy(y)
            logits = net(X)
        else:
            X, y, age = feed.next()
            X, y = torch.from_numpy(X), torch.from_numpy(y)
            logits, state = forward_from(net, X, feed.state)
            feed.keep_state(state)
        loss = F.cross_entropy(logits.reshape(-1, K), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        right = (logits.detach().argmax(-1) == y).float()
        recent.append([loss.item(), right.mean().item()])
        if feed is not None and (age >= OLD).any():
            old.append(right[torch.from_numpy(age >= OLD)].mean().item())
        if (u + 1) % 100 == 0 or u + 1 == updates:
            a = np.mean(recent, 0)
            row = dict(update=u + 1, loss=round(float(a[0]), 4), right_pct=round(100 * float(a[1]), 2))
            if feed is not None:
                row["old_right_pct"] = round(100 * float(np.mean(old)), 2) if old else None
            log.append(row)
            recent, old = [], []
            if not quiet:
                extra = f"  old streams {row['old_right_pct']}% right" if feed is not None else ""
                print(f"{time.strftime('%H:%M:%S')} {CUPS} KX s{seed} {kind} update {u + 1:5d}/{updates}  loss {a[0]:.4f} "
                      f"({100 * a[1]:.2f}% right){extra}  {(time.perf_counter() - t0) / (u + 1):.3f} s/update", flush=True)
    return log, round(time.perf_counter() - t0, 1)


def score(net, quick=False):
    long = c2b.long_test(net, CUPS, B=10, T=64) if quick else c2b.long_test(net, CUPS)
    return dict(bands=cs.bench(net, CUPS), bands_cut=cs.bench(net, CUPS, cut=True), long=long)


def net_path(seed):
    return NETS / f"k3_cups_s{seed}.pt"


def load(seed, path=None):
    """A KX run's network as it was after the 6,000 updates from rest."""
    net = c2g.make(CUPS, "K3", seed)
    net.load_state_dict(torch.load(path or net_path(seed)))
    return net


# ------------------------------------------------------------------------------------ runs
def run_kx(seed, long=LONG, spell_updates=SPELL, save=True, quick=False):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    net, log, seconds = c2.train_copy(CUPS, "K3", seed, long, quiet=quick, maker=c2g.make)   # CS2g's K3 run, call for call
    res = dict(task=CUPS, arm="KX", seed=seed, updates=long, spell=spell_updates, rate=LR_SPELL, keep=KEEP,
               max_age=MAX_AGE, trained=c2g.trained_numbers(net), widths=list(net.widths), log=log, seconds=seconds,
               before=score(net, quick))
    if save:
        NETS.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), net_path(seed))
    (OUT / f"KX_{CUPS}_s{seed}_before.json").write_text(json.dumps(res, indent=1))
    print(f"[KX s{seed}] before: bands {res['before']['bands']} long {res['before']['long']}", flush=True)
    for kind in KINDS:
        twin = copy.deepcopy(net)
        lg, sec = spell(twin, seed, kind, spell_updates, quiet=quick)
        res[kind] = dict(log=lg, seconds=sec, **score(twin, quick))
        print(f"[KX s{seed}] {kind}: bands {res[kind]['bands']} long {res[kind]['long']}", flush=True)
    (OUT / f"KX_{CUPS}_s{seed}.json").write_text(json.dumps(res, indent=1))
    return res


def warm(task):
    """Work out the looped layer's width for the task before CS2h's practice starts. For the planner task CS2h's
    train() swaps the planner's maker for K3's, and its width rule asks that maker for LF's size: with the width
    not yet worked out the rule calls itself without end (CS2h's selftest had worked it out a step earlier, so it
    did not show). The width, the network and every setting are unchanged by this (selftest 7)."""
    return h.loop_width(task)


def run(arm, task, seed):
    if arm == "KX":
        run_kx(seed)
    else:
        if arm == "K3":
            warm(task)
        h.run(arm, task, seed)                               # CS2h's own run; it writes to this folder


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
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_state2i.py"), "run", "--arm", a, "--task", t,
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
    with contextlib.redirect_stdout(io.StringIO()):
        h.digest()                                           # Part A's table and marks, written to this folder
    part_a = (OUT / "digest.txt").read_text().splitlines()[1:]
    res = {}
    for p in sorted(OUT.glob(f"KX_{CUPS}_s?.json")):
        r = json.loads(p.read_text())
        res[r["seed"]] = r
    lines = [f"CS2i (circuit_state2i.py; {MARKS}): the tied link: its other jobs, the seed that fades, and the tie or "
             "the sharpness.",
             "PART A: CS2h's 18 runs, made, run and printed by circuit_state2h.py's own code. Its marks A1, A2, KK and KP "
             "are this test's marks of the same names."] + part_a
    lines += ["", f"PART B: the seed that fades. KX is CS2g's K3 on the cups after the same {LONG:,} updates from rest "
                  f"('before'). 'carry' and 'rest' are two copies of that one network after {SPELL:,} more updates at a "
                  f"rate of {LR_SPELL}:",
              f"'carry' in a continuing stream (a stream is carried on {KEEP:.0%} of the time, for {MAX_AGE} updates at "
              f"most), 'rest' from rest as before. Tests as above. 'old': per cent of practice beats right, over the last "
              f"100 updates, on streams that had run {OLD} updates or more.",
              "seed stage    1-32  33-64 65-128 129-256     cut    long whole    loss    old s/update"]
    for s in SEEDS + MORE:
        r = res.get(s)
        if r is None:
            continue
        for stage in ("before",) + KINDS:
            d = r[stage]
            lg = r["log"] if stage == "before" else d["log"]
            per = r["seconds"] / r["updates"] if stage == "before" else d["seconds"] / max(1, r["spell"])
            old = lg[-1].get("old_right_pct")
            b = d["bands"]
            lines.append(f"{s:4d} {stage:6s} {b['1-32']:6.2f} {b['33-64']:6.2f} {b['65-128']:6.2f} {b[FAR]:7.2f} "
                         f"{d['bands_cut'][FAR]:7.2f} {d['long']['late_pct']:7.2f} {d['long']['perfect_streams']:5d} "
                         f"{lg[-1]['loss']:7.4f} {(f'{old:6.2f}' if old is not None else '     -')} {per:8.3f}")
    word = lambda ok: "not all in" if ok is None else "PASS" if ok else "FAIL"  # noqa: E731
    far = lambda stage, seeds: [res[s][stage]["bands"][FAR] for s in seeds if s in res]  # noqa: E731
    late = lambda stage, seeds: [res[s][stage]["long"]["late_pct"] for s in seeds if s in res]  # noqa: E731
    full = lambda v: None if len(v) < len(SEEDS) else all(x >= 90.0 for x in v)  # noqa: E731
    v0, v1, v2, vr = far("before", SEEDS), far("carry", SEEDS), late("carry", SEEDS), far("rest", SEEDS)
    same = None if len(v0) < len(SEEDS) else all(abs(x - CS2G[s]) <= 2.0 for s, x in zip(SEEDS, v0))
    lines += ["", "MARKS OF PART B (each on every one of seeds 1-3; at least 90%)",
              f"  C0  KX 'before', beats 129-256 {v0} against CS2g's K3 {[CS2G[s] for s in SEEDS]}, within 2 points: "
              f"{word(same)}",
              f"  C1  after 'carry', beats 129-256 {v1}: {word(full(v1))} ({sum(x >= 90.0 for x in v1)} of {len(v1)} seeds)",
              f"  C2  after 'carry', the long test's beats 1,025-2,048 {v2}: {word(full(v2))} "
              f"({sum(x >= 90.0 for x in v2)} of {len(v2)} seeds)",
              f"  The control: after 'rest', beats 129-256 {vr}: {sum(x < 90.0 for x in vr)} of {len(vr)} seeds under 90% "
              f"(long test {late('rest', SEEDS)})",
              f"  Seeds 4-6, reported: beats 129-256 before {far('before', MORE)}, after 'carry' {far('carry', MORE)}, "
              f"after 'rest' {far('rest', MORE)};",
              f"                       long test before {late('before', MORE)}, after 'carry' {late('carry', MORE)}, "
              f"after 'rest' {late('rest', MORE)}"]
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def check():
    global OUT
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    rng = np.random.default_rng(5)
    net = c2g.make(CUPS, "K3", 1)
    X = torch.from_numpy(cs.streams(CUPS, 6, 14, rng)[0])
    with torch.no_grad():
        whole = net(X)
        z, _ = forward_from(net, X)
        za, st = forward_from(net, X[:, :5])
        zb, _ = forward_from(net, X[:, 5:], st)
    say("1. the forward pass that can go on gives the circuit's own answers from rest, and a stream cut in two and "
        "carried across the cut gives the same answers as the stream whole", torch.equal(z, whole)
        and torch.allclose(torch.cat([za, zb], 1), whole, atol=1e-5),
        f"largest difference across the cut {(torch.cat([za, zb], 1) - whole).abs().max().item():.1e}")

    feed = Carried(net, np.random.default_rng(6), B=5, T=8, keep=1.0, max_age=4)
    outs, ages, ys = [], [], []
    with torch.no_grad():
        for _ in range(4):
            Xc, yc, age = feed.next()
            lg, st = forward_from(net, torch.from_numpy(Xc), feed.state)
            feed.keep_state(st)
            outs.append(lg)
            ages.append(age.tolist())
            ys.append(yc)
        long_all = net(torch.from_numpy(feed.X))
        y_all = feed.y.copy()
        Xc, yc, age = feed.next()
        r_in, r_vs, r_vo = c2c._rest(net, 5)
        fresh = (age == 0).all() and torch.equal(feed.state[0], r_in) and torch.equal(feed.state[2], r_vo) \
            and all(torch.equal(a, b) for a, b in zip(feed.state[1], r_vs))
    say("2. four updates of a stream that is always carried on are the 32-beat stream whole: the same lanes, answers "
        "and circuit answers; at its age limit every stream is replaced and the circuit starts from rest",
        torch.allclose(torch.cat(outs, 1), long_all, atol=1e-5) and np.array_equal(np.concatenate(ys, 1), y_all)
        and ages == [[j] * 5 for j in range(4)] and fresh,
        f"largest difference {(torch.cat(outs, 1) - long_all).abs().max().item():.1e}")

    feed = Carried(net, np.random.default_rng(7), B=5, T=8, keep=0.0)
    with torch.no_grad():
        good = True
        for _ in range(3):
            Xc, yc, age = feed.next()
            lg, st = forward_from(net, torch.from_numpy(Xc), feed.state)
            feed.keep_state(st)
            good &= torch.equal(lg, net(torch.from_numpy(Xc))) and (age == 0).all()
    feed = Carried(net, np.random.default_rng(8))
    share, top = [], 0
    for _ in range(400):
        _, _, age = feed.next()
        share.append((age == 0).mean())
        top = max(top, int(age.max()))
    say("3. a stream never carried on is CS1's practice from rest; with the test's settings about a quarter of the "
        "streams are fresh at each update and none is older than 15 updates", good and 0.22 < np.mean(share[1:]) < 0.30
        and top == MAX_AGE - 1, f"fresh share {np.mean(share[1:]):.3f}, oldest {top}")

    before = [p.detach().clone() for p in net.parameters()]
    fine, moved = True, []
    for kind in KINDS:
        twin = copy.deepcopy(net)
        with torch.no_grad():
            fine &= torch.equal(twin(X), whole)
        lg, _ = spell(twin, 1, kind, updates=2, quiet=True)
        fine &= len(lg) == 1 and np.isfinite(lg[0]["loss"]) and (("old_right_pct" in lg[0]) == (kind == "carry"))
        moved.append(any(not torch.equal(a, b) for a, b in zip(before, twin.parameters())))
    say("4. a copy of the network gives the network's answers; two updates of each kind are finite and change the copy "
        "and leave the network as it was", fine and all(moved)
        and all(torch.equal(a, b) for a, b in zip(before, net.parameters())))

    keep_out = OUT
    with tempfile.TemporaryDirectory() as tmp:
        OUT = h.OUT = Path(tmp)
        try:
            res = run_kx(1, long=2, spell_updates=2, save=False, quick=True)
            path = Path(tmp) / "net.pt"
            trained, _, _ = c2.train_copy(CUPS, "K3", 1, 2, quiet=True, maker=c2g.make)
            torch.save(trained.state_dict(), path)
            with torch.no_grad():
                back = torch.equal(load(1, path)(X), trained(X)) and not torch.equal(trained(X), whole)
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                digest()
            text = buf.getvalue()
        finally:
            OUT = h.OUT = keep_out
    say("5. a run of two updates and two-update spells writes 'before', 'carry' and 'rest' with every score; a saved "
        "network read back gives the same answers; the digest prints with only that run in",
        all(k in res for k in ("before",) + KINDS) and all(FAR in res[k]["bands"] and "late_pct" in res[k]["long"]
                                                         for k in ("before",) + KINDS)
        and back and "C1  after 'carry'" in text and "not all in" in text and "   1 carry" in text)
    say("6. 24 planned runs, none twice; 18 of them are CS2h's; they are written to this test's folder",
        len(RUNS) == 24 and len(set(RUNS)) == 24 and RUNS[6:] == list(h.RUNS) and h.OUT == OUT
        and OUT.name == "circuit_state2i")
    width = h.loop_width(h.PLAN)
    h.loop_width.cache_clear()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            h.train("K3", h.PLAN, 1, updates=1)
        cold = False
    except RecursionError:
        cold = True
    h.loop_width.cache_clear()
    with contextlib.redirect_stdout(io.StringIO()):
        pnet, plog, _ = h.train("K3", h.PLAN, 1, updates=1) if warm(h.PLAN) else (None, [], 0)
    say("7. CS2h's planner run fails when the looped layer's width has not been worked out first (its width rule "
        "calls itself), and runs once it has, as this script's run does; the width is the same",
        cold and len(plog) == 1 and np.isfinite(plog[0]["loss"]) and pnet.widths[1] == width
        and h.cp.make.__name__ == "make", f"{width} looped cells")
    torch.set_num_threads(1)
    for kind in KINDS:
        twin = copy.deepcopy(net)
        t0 = time.perf_counter()
        spell(twin, 1, kind, updates=3, quiet=True)
        dt = (time.perf_counter() - t0) / 3
        print(f"  timing a '{kind}' update: {dt:.3f} s on one thread ({dt * SPELL / 60:.0f} min for {SPELL:,})", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--arm", choices=("KX", "T1", "T2", "K3"))
    ap.add_argument("--task", choices=(CUPS,) + h.OTHERS + (h.PLAN,))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=24)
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
