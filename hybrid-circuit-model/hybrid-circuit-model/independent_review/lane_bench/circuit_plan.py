"""CS3: can the circuit carry out a plan? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs3_plan.txt (3:22 am Sydney time).

PLAN: a wish (one of eight shapes, given as its legs' headings) comes on and stays on; each "leg done" event moves the
plan to the next leg; after every beat the network says idle, the heading of the leg now being drawn, or done.
Nothing on the lanes says which leg it is: the place in the plan is a count that only the network keeps.
Arms:
  G    CS1's GRU                         LS   CS2's loop circuit with two-switch links
  L    CS1's plain layered circuit       DL   the looped layer of ChatGPT's SX test, as rebuilt in CS2d (arm D0):
  LF   CS1's loop circuit                     ChatGPT's cell and layer, with a learned input layer and a linear readout
Practice and schedule are CS1's, on streams of 48 beats. Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u circuit_plan.py check
  python -I -B -u circuit_plan.py run --arm G|L|LF|LS|DL --seed 1 [--updates 2000]
  python -I -B -u circuit_plan.py all [--jobs 15] [--updates 2000]
  python -I -B -u circuit_plan.py digest [--updates 2000]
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
import circuit_state2d as c2d  # noqa: E402

OUT = HERE / "results" / "circuit_plan"
TASK = "PLAN"
WISHES = (("line", (0,)), ("corner-left", (0, 1)), ("corner-right", (0, 3)), ("hook-left", (0, 1, 2)),
          ("hook-right", (0, 3, 2)), ("square-left", (0, 1, 2, 3)), ("square-right", (0, 3, 2, 1)),
          ("zigzag", (0, 1, 0, 1)))
NW = len(WISHES)
EV_DONE, NC, K = NW, NW + 3, 6                             # lanes: 8 wishes, "leg done", two fillers; six answers
IDLE, DONE = 0, 5                                          # answers 1..4 are headings 0..3
LEGS = np.array([len(h) for _, h in WISHES])
HEAD = np.zeros((NW, 4), dtype=np.int64)
for _i, (_n, _h) in enumerate(WISHES):
    HEAD[_i, :len(_h)] = _h
ARMS = ("G", "L", "LF", "LS", "DL")
SEEDS = cs.SEEDS
UPDATES, T_TRAIN, B_TRAIN = cs.UPDATES, 48, cs.B_TRAIN
B_TEST, T_TEST, BENCH_SEED = cs.B_TEST, cs.T_TEST, cs.BENCH_SEED
P_NORMAL, P_SLOW = 0.5, 0.15
FAR = cs.FAR

# CS1's classes are built from its tables of lanes and classes; PLAN is added to them here, for this process only.
cs.ACTIONS[TASK] = tuple(n for n, _ in WISHES) + ("legdone",)
cs.CLASSES[TASK] = K
cs.TASKS = tuple(cs.ACTIONS)
TASK_ID = cs.TASKS.index(TASK)


# ------------------------------------------------------------------------------------ the streams
def plan_streams(B, T, rng, p):
    """B fresh streams of T beats: the lanes (B, T, 11), the answer after each beat (B, T), and the episode each beat
    belongs to (B, T; 0 between episodes)."""
    wish = np.full(B, -1)
    k, tail, epc = np.zeros(B, dtype=np.int64), np.zeros(B, dtype=np.int64), np.zeros(B, dtype=np.int64)
    gap = rng.integers(2, 7, B)                              # idle beats still to come
    X = np.zeros((B, T, NC), dtype=np.float32)
    y, ep = np.zeros((B, T), dtype=np.int64), np.zeros((B, T), dtype=np.int64)
    rows = np.arange(B)
    for t in range(T):
        idle = wish < 0
        start = idle & (gap == 0)
        gap[idle & ~start] -= 1
        n = int(start.sum())
        if n:
            wish[start], k[start] = rng.integers(0, NW, n), 0
            epc[start] += 1
        ev = np.where(rng.random(B) < p, EV_DONE, EV_DONE + 1 + rng.integers(0, 2, B))
        on = wish >= 0
        w = np.maximum(wish, 0)
        adv = on & (ev == EV_DONE) & (k < LEGS[w])
        k[adv] += 1
        fin = on & (k >= LEGS[w])
        just = adv & fin
        nj = int(just.sum())
        if nj:
            tail[just] = rng.integers(1, 4, nj)
        X[rows, t, ev] = 1.0
        X[rows[on], t, wish[on]] = 1.0
        y[:, t] = np.where(~on, IDLE, np.where(fin, DONE, 1 + HEAD[w, np.minimum(k, 3)]))
        ep[on, t] = epc[on]
        old = fin & ~just                                    # a finished wish runs down its tail, then goes off
        tail[old] -= 1
        off = fin & (tail == 0) & ~just
        no = int(off.sum())
        if no:
            wish[off], gap[off] = -1, rng.integers(2, 7, no)
    return X, y, ep


# ------------------------------------------------------------------------------------ the networks
class PlanDLayer(c2d.DLayer):
    """circuit_state2d.DLayer (ChatGPT's SX looped layer, rebuilt) for 11 lanes and 6 answers. Same cell, same
    starting rules, same seeding; only the numbers of lanes and answers differ."""

    def __init__(self, seed, width):
        nn.Module.__init__(self)
        torch.manual_seed(seed * 7 + 3)
        self.width, self.lanes, self.cells_out, self.cut = width, False, False, False
        source = 32
        self.receive = nn.Linear(NC, source)
        m = self.n = source + width
        self.logit_g = nn.Parameter(torch.randn(width, m) * .45)
        self.pair = nn.Parameter(torch.randn(2, width, m) * .8)
        self.rest = nn.Parameter(torch.randn(2, width) * .1)
        self.log_speed = nn.Parameter(torch.linspace(-.05, 1.7, width))
        self.sharp = nn.Parameter(torch.zeros(width))
        self.k_slope = 3.8
        self.output = nn.Linear(width, K)


@functools.lru_cache(maxsize=None)
def shape_of(arm):
    """The size at which the arm's trainable count is nearest to LF's (width 48)."""
    target = cs.StateCircuit(TASK, True, 1, cs.W).trainable()
    if arm == "LF":
        return cs.W
    if arm in ("G", "L"):
        return cs.sizes(TASK)[arm]
    if arm == "LS":
        return min(range(30, 49), key=lambda w: abs(c2.LoopCircuit(TASK, 1, w, two_switch=True).trainable() - target))
    return min(range(100, 221), key=lambda w: abs(PlanDLayer(1, w).trainable() - target))


def make(arm, seed):
    s = shape_of(arm)
    if arm == "G":
        return cs.StateGRU(TASK, seed, s)
    if arm in ("L", "LF"):
        return cs.StateCircuit(TASK, arm == "LF", seed, s)
    if arm == "LS":
        return c2.LoopCircuit(TASK, seed, s, two_switch=True)
    return PlanDLayer(seed, s)


# ------------------------------------------------------------------------------------ practice
def train(arm, seed, updates=UPDATES, quiet=False):
    """circuit_state.train's steps on PLAN streams."""
    torch.manual_seed(seed)
    net = make(arm, seed)
    lr0 = 1e-3 if arm == "G" else 0.02
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    rng = np.random.default_rng([seed, 31, TASK_ID])
    if not quiet:
        print(f"circuit_plan {arm} s{seed}: {net.trainable():,} trainable, {NC} lanes, {K} answers; {updates} updates "
              f"of {B_TRAIN} streams x {T_TRAIN} beats, lr {lr0}", flush=True)
    log, recent, t0 = [], [], time.perf_counter()
    for u in range(updates):
        X, y, _ = plan_streams(B_TRAIN, T_TRAIN, rng, P_NORMAL)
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
                print(f"{time.strftime('%H:%M:%S')} {arm} s{seed} update {u + 1:5d}/{updates}  loss {a[0]:.4f} "
                      f"({100 * a[1]:.2f}% right)  {(time.perf_counter() - t0) / (u + 1):.3f} s/update", flush=True)
    return net, log, round(time.perf_counter() - t0, 1)


# ------------------------------------------------------------------------------------ the tests
def bench(net, kind, cut=False, B=B_TEST, T=T_TEST):
    """Per cent of beats with the right answer by band of beats and overall, and the share of whole shapes with every
    beat right, on fresh streams that depend only on the test's kind."""
    rng = np.random.default_rng([BENCH_SEED, 99, TASK_ID, int(kind == "SLOW")])
    X, y, ep = plan_streams(B, T, rng, P_SLOW if kind == "SLOW" else P_NORMAL)
    if cut:
        net.cut = True
    with torch.no_grad():
        right = (net(torch.from_numpy(X)).argmax(-1) == torch.from_numpy(y)).numpy()
    if cut:
        net.cut = False
    out = {name: round(100.0 * float(right[:, lo:hi].mean()), 2) for name, lo, hi in cs.BANDS if hi <= T}
    out["all"] = round(100.0 * float(right.mean()), 2)
    good = total = 0
    for b in range(B):
        for e in range(1, int(ep[b].max()) + 1):
            m = ep[b] == e
            if m[-1] or not m.any():                         # a shape cut off by the end of the stream is not counted
                continue
            total += 1
            good += bool(right[b][m].all())
    out["shapes"] = total
    out["whole_shapes_pct"] = round(100.0 * good / max(total, 1), 2)
    return out


def run(arm, seed, updates):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    net, log, seconds = train(arm, seed, updates)
    res = dict(task=TASK, arm=arm, seed=seed, updates=updates, trainable=net.trainable(), size=shape_of(arm),
               normal=bench(net, "NORMAL"), slow=bench(net, "SLOW"), log=log, seconds=seconds)
    if arm in ("LF", "LS", "DL"):
        res["normal_cut"] = bench(net, "NORMAL", cut=True)
    tag = "" if updates == UPDATES else f"_u{updates}"
    (OUT / f"{arm}_s{seed}{tag}.json").write_text(json.dumps(res, indent=1))
    print(f"[{arm} s{seed}] normal {res['normal']} slow {res['slow']}", flush=True)


def run_all(jobs, updates):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    tag = "" if updates == UPDATES else f"_u{updates}"
    todo = [(a, s) for a in ("DL", "G", "LF", "LS", "L") for s in SEEDS if not (OUT / f"{a}_s{s}{tag}.json").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live, bad = [], 0
    while todo or live:
        while todo and len(live) < jobs:
            a, s = todo.pop(0)
            log = open(OUT / "logs" / f"{a}_s{s}{tag}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_plan.py"), "run", "--arm", a, "--seed", str(s),
                   "--updates", str(updates)]
            live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log, (a, s)))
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
def digest(updates=UPDATES):
    tag = "" if updates == UPDATES else f"_u{updates}"
    res = {}
    for a in ARMS:
        for s in SEEDS:
            p = OUT / f"{a}_s{s}{tag}.json"
            if p.exists():
                res[(a, s)] = json.loads(p.read_text())
    lines = ["CS3 (circuit_plan.py; pass_marks_cs3_plan.txt): can the circuit carry out a plan?",
             f"Per cent of beats with the right answer on {B_TEST} fresh streams of {T_TEST} beats (bench seed "
             f"{BENCH_SEED}). NORMAL: 'leg done' on half the beats, as practised; SLOW: on 15% of beats, never "
             "practised.",
             f"Practice: {updates} updates of {B_TRAIN} streams of {T_TRAIN} beats. 'shapes': whole shapes with every "
             "beat right. 'cut': NORMAL beats 129-256 with the loop cut. Loss: last 100 updates.",
             "",
             "arm seed trainable size | NORMAL 1-32  33-64 65-128 129-256 shapes | SLOW   all shapes |    cut    loss "
             "<0.05 at s/update"]
    for (a, s), r in res.items():
        n, sl = r["normal"], r["slow"]
        cut = f"{r['normal_cut'][FAR]:6.2f}" if "normal_cut" in r else "     -"
        fu = c2.first_under(r["log"])
        lines.append(f"{a:3s} {s:4d} {r['trainable']:9,d} {r['size']:4d} | {n['1-32']:11.2f} {n['33-64']:6.2f} "
                     f"{n['65-128']:6.2f} {n[FAR]:7.2f} {n['whole_shapes_pct']:6.2f} | {sl['all']:10.2f} "
                     f"{sl['whole_shapes_pct']:6.2f} | {cut} {r['log'][-1]['loss']:7.4f} "
                     f"{(str(fu) if fu else '-'):>8s} {r['seconds'] / r['updates']:8.3f}")
    nf = lambda a: [res[(a, s)]["normal"][FAR] for s in SEEDS if (a, s) in res]  # noqa: E731
    sl = lambda a: [res[(a, s)]["slow"]["all"] for s in SEEDS if (a, s) in res]  # noqa: E731
    full = lambda a: len(nf(a)) == len(SEEDS)  # noqa: E731
    lines += ["", f"MARKS at {updates} updates (each on every one of seeds 1-3; pass is at least 90% in NORMAL beats "
                  "129-256 and in SLOW)"]
    v_ok = None
    if full("G"):
        v_ok = all(x >= 90.0 for x in nf("G") + sl("G"))
        lines.append(f"  V     G  NORMAL {nf('G')} SLOW {sl('G')}: {'PASS' if v_ok else 'FAIL (no circuit arm is judged)'}")
    else:
        lines.append(f"  V     G  NORMAL {nf('G')} SLOW {sl('G')}: not all seeds in")
    if full("L"):
        ok = all(x < 90.0 for x in sl("L"))
        lines.append(f"  N     L  NORMAL {nf('L')} SLOW {sl('L')}: "
                     f"{'PASS (a fading count is not enough)' if ok else 'FAIL (the plain circuit does it)'}")
    for a in ("DL", "LS", "LF"):
        if full(a):
            ok = all(x >= 90.0 for x in nf(a) + sl(a))
            lines.append(f"  P-{a:2s}  NORMAL {nf(a)} SLOW {sl(a)}: {'PASS' if ok else 'FAIL'}"
                         + ("" if v_ok else " (not judged: V has not passed)"))
        else:
            lines.append(f"  P-{a:2s}  NORMAL {nf(a)} SLOW {sl(a)}: not all seeds in")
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
    # 1. the streams, against a second, step-by-step reading of the lanes alone
    for p in (P_NORMAL, P_SLOW):
        X, y, ep = plan_streams(60, 300, np.random.default_rng(5), p)
        bad, gaps, tails, lens = 0, [], [], []
        for b in range(60):
            wish, k, idle_run, done_run, start_t = -1, 0, 0, 0, 0
            for t in range(300):
                lanes = np.flatnonzero(X[b, t])
                w = [int(i) for i in lanes if i < NW]
                e = [int(i) for i in lanes if i >= NW]
                bad += len(e) != 1 or len(w) > 1
                if w and wish < 0:
                    wish, k, start_t = w[0], 0, t
                    if t:
                        gaps.append(idle_run)
                    idle_run = 0
                elif not w and wish >= 0:
                    tails.append(done_run - 1)
                    lens.append(t - start_t)
                    wish, done_run = -1, 0
                if wish >= 0:
                    bad += w[0] != wish
                    legs = WISHES[wish][1]
                    if e[0] == EV_DONE and k < len(legs):
                        k += 1
                    if k >= len(legs):
                        want = DONE
                        done_run += 1
                    else:
                        want = 1 + legs[k]
                else:
                    want, idle_run = IDLE, idle_run + 1
                bad += want != y[b, t]
                bad += (ep[b, t] > 0) != (wish >= 0)
        share = np.bincount(y.ravel(), minlength=K) / y.size
        say(f"1. p = {p}: answers follow the rule; one event a beat; gaps of 2-6 beats; a finished wish stays 1-3 beats",
            bad == 0 and min(gaps) >= 2 and max(gaps) <= 6 and min(tails) >= 1 and max(tails) <= 3,
            f"{len(lens)} shapes, mean length {np.mean(lens):.1f} beats (longest {max(lens)}); share of each answer "
            f"{np.round(share, 3).tolist()}")
    X, y, ep = plan_streams(8, 20, np.random.default_rng(5), P_NORMAL)
    # 2. sizes
    n = {a: make(a, 1).trainable() for a in ARMS}
    say("2. trainable counts within 10%", max(n.values()) / min(n.values()) - 1.0 <= 0.10,
        ", ".join(f"{a} {v:,} (size {shape_of(a)})" for a, v in n.items()))
    # 3. one update of each arm: finite; answers depend on earlier beats only; the loop arms read their loop
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for a in ARMS:
        net = make(a, 2)
        z = net(Xt)
        loss = F.cross_entropy(z.reshape(-1, K), yt.reshape(-1))
        loss.backward()
        fin = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        with torch.no_grad():
            causal = torch.allclose(z[:, :9], net(Xt[:, :9]), atol=1e-5)
            moved = None
            if a in ("LF", "LS", "DL"):
                net.cut = True
                moved = (net(Xt) - z).abs().max().item()
                net.cut = False
        say(f"3. {a}: one update is finite, answers are causal" + (", and cutting the loop changes them" if moved
                                                                    is not None else ""),
            fin and causal and z.shape == (8, 20, K) and (moved is None or moved > 1e-5),
            f"loss {loss.item():.4f} (a blind guess {math.log(K):.4f})")
    # 4. the bench repeats, and differs between its two kinds
    net = make("G", 1)
    b1, b2, b3 = bench(net, "NORMAL", B=20, T=64), bench(net, "NORMAL", B=20, T=64), bench(net, "SLOW", B=20, T=64)
    say("4. the bench streams repeat exactly, and SLOW's are other streams with fewer shapes", b1 == b2
        and b3["shapes"] < b1["shapes"], f"{b1['shapes']} and {b3['shapes']} whole shapes in 20 streams of 64 beats")
    # 5. timing (scores nothing)
    torch.set_num_threads(1)
    rng = np.random.default_rng(9)
    for a in ARMS:
        net = make(a, 1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-9)
        t0 = time.perf_counter()
        for _ in range(2):
            Xb, yb, _ = plan_streams(B_TRAIN, T_TRAIN, rng, P_NORMAL)
            loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, K), torch.from_numpy(yb).reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        dt = (time.perf_counter() - t0) / 2
        print(f"  timing {a}: {dt:.2f} s an update on one thread ({dt * UPDATES / 60:.0f} min for {UPDATES})", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--jobs", type=int, default=15)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.arm, a.seed, a.updates)
    elif a.cmd == "all":
        run_all(a.jobs, a.updates)
        digest(a.updates)
    else:
        digest(a.updates)


if __name__ == "__main__":
    main()
