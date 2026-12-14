"""CS2g: which of our cell's freedoms keeps it from the cups game? (15 December 2026)
Marks and predictions, written before this script existed: pass_marks_cs2g_freedoms.txt (4:13 am Sydney time).

ChatGPT's cell is our cell with three freedoms taken away: (a) the gate has a fixed centre and one sharpness, where
ours has a trainable gain and threshold for each of two gates; (b) links start strongly signed; (c) a link's pair to
the high rail and its pair to the low rail share one total. All arms are CS2f's F1 build (five lanes, 32 input cells,
one looped layer, output cells) run by CS1's own forward pass:
  K1    F1 with its gates fixed            K12   both
  K2    F1 with a signed start             K3    ChatGPT's link kept, read through a centred pair with one sharpness
The streams, the practice and the tests are CS1's own code. Processors only. No network is saved.

usage (from lane_bench/):
  python -I -B -u circuit_state2g.py check
  python -I -B -u circuit_state2g.py run --arm K1|K2|K12|K3 --seed 1
  python -I -B -u circuit_state2g.py all [--jobs 12]
  python -I -B -u circuit_state2g.py digest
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
import circuit_state2f as c2f  # noqa: E402

OUT = HERE / "results" / "circuit_state2g"
TASK, SEEDS, UPDATES, FAR = c2f.TASK, cs.SEEDS, 6000, cs.FAR
N_IN = c2f.N_IN
ARMS = ("K1", "K2", "K12", "K3")
PLAN = [(a, s) for a in ARMS for s in SEEDS]
NAMES = {"K1": "gates fixed", "K2": "signed start", "K12": "signed start and gates fixed",
         "K3": "ChatGPT's link kept, centred pair with one sharpness"}


def spans(net):
    """(layer, first and one-past-last source in use) for the looped layer and the output cells."""
    C, O = net.layers[1], net.Lout
    return (C, net.NC, C.d_in), (O, net.NC + N_IN, O.d_in)


def draws(seed, k, width, m):
    """The normal draws behind ChatGPT's starting link: one for g and two for t, for layer k of this seed."""
    g = torch.Generator().manual_seed(seed * 71 + 19 + k)
    return torch.randn(width, m, generator=g), torch.randn(2, width, m, generator=g)


def signed_start(net, seed):
    """ChatGPT's starting link written in our four conductances: g(1 + t) on the rising gate and g(1 - t) on the
    falling gate, with one t for the high rail and one for the low. Starting values only."""
    with torch.no_grad():
        for k, (layer, a, b) in enumerate(spans(net)):
            d, m = layer.d_in, b - a
            ng, nt = draws(seed, k, layer.width, m)
            g, t = torch.sigmoid(0.45 * ng) / m, torch.tanh(0.8 * nt)
            lg = lambda p: torch.logit(p.clamp(1e-7, 0.999))  # noqa: E731
            layer.w_up[:, a:b], layer.w_up[:, d + a:d + b] = lg(g * (1 + t[0])), lg(g * (1 - t[0]))
            layer.w_dn[:, a:b], layer.w_dn[:, d + a:d + b] = lg(g * (1 + t[1])), lg(g * (1 - t[1]))
    return net


def fix_gates(net):
    for k in (1, 2):                                         # the input cells' and the looped cells' gates
        net.gate_a[k].requires_grad_(False)
        net.gate_b[k].requires_grad_(False)
    return net


class TiedLayer(nn.Module):
    """A layer whose links from the sources in use are ChatGPT's link, trained as one g and two t's: conductance
    g(1 + t) on the rising gate and g(1 - t) on the falling gate, g = sigmoid/m. Bias, leak and capacitance are the
    wrapped layer's own."""

    def __init__(self, base, a, b, ng, nt):
        super().__init__()
        self.base, self.a, self.b = base, a, b
        self.width, self.d_in = base.width, base.d_in
        base.w_up.requires_grad_(False)
        base.w_dn.requires_grad_(False)
        self.logit_g = nn.Parameter(0.45 * ng)
        self.pair = nn.Parameter(0.8 * nt)

    @property
    def mask(self):
        return self.base.mask

    def physical(self, dtype=torch.float32):
        m = self.b - self.a
        g, t = torch.sigmoid(self.logit_g.to(dtype)) / m, torch.tanh(self.pair.to(dtype))
        z0 = torch.zeros(self.width, self.a, dtype=dtype)
        z1 = torch.zeros(self.width, self.d_in - self.b, dtype=dtype)
        rows = [torch.cat([z0, g * (1 + t[i]), z1, z0, g * (1 - t[i]), z1], 1) for i in (0, 1)]
        return (torch.cat(rows, 0),) + tuple(self.base.physical(dtype)[1:])


class TiedNet(c2b.WideLoop):
    """F1's build with ChatGPT's link in the looped layer and the output cells, and gates that are a matched pair
    at a fixed centre with one learned sharpness a cell (clamped to e^-2..e^2, as ChatGPT's is)."""

    def _gates(self, k, m):
        if k == 0:
            return super()._gates(k, m)
        r = torch.sigmoid(self.kgain[k - 1] * self.sharp[k - 1].clamp(-2.0, 2.0).exp().float() * (m - self.centre[k - 1]))
        return r, 1.0 - r


def tied(seed, n):
    """K12's start (the signed start, then CS2f's lively centring), with the links and the gates then held in
    ChatGPT's form: the same conductances and the same centres at the start (selftest 2)."""
    net = c2f.lively(signed_start(c2f.bare(seed, n), seed), seed)
    net.__class__ = TiedNet
    net.kgain = c2f.gains(net)
    net.sharp = nn.ParameterList([nn.Parameter(torch.zeros(w, dtype=torch.float64)) for w in net.widths])
    with torch.no_grad():                                    # a rising gate is sigmoid(a v + b): its centre is -b / a
        net.centre = [(-net.gate_b[k + 1][:w] / net.gate_a[k + 1][:w]).float() for k, w in enumerate(net.widths)]
    for k in (1, 2):                                         # the old gate numbers are not used and not trained
        net.gate_a[k].requires_grad_(False)
        net.gate_b[k].requires_grad_(False)
    (C, a, b), (O, ao, bo) = spans(net)
    net.layers[1] = TiedLayer(C, a, b, *draws(seed, 0, C.width, b - a))
    net.Lout = TiedLayer(O, ao, bo, *draws(seed, 1, O.width, bo - ao))
    return net


def make(task, arm, seed):
    assert task == TASK
    n = c2f.loop_width()
    if arm == "K1":
        return fix_gates(c2f.make(TASK, "F1", seed))
    if arm == "K3":
        return tied(seed, n)
    net = c2f.lively(signed_start(c2f.bare(seed, n), seed), seed)
    return fix_gates(net) if arm == "K12" else net


def trained_numbers(net):
    """Numbers that practice changes: every parameter that is trained, less the links that are switched off."""
    tot = sum(p.numel() for p in net.parameters() if p.requires_grad)
    dead = sum(2 * int((layer.mask == 0).sum().item()) for layer in list(net.layers) + [net.Lout]
               if not isinstance(layer, TiedLayer))
    return tot - dead


def sign_strength(layer, a, b):
    """Mean size of t = (rising - falling) / (rising + falling) over a layer's links in use, to the high rail."""
    with torch.no_grad():
        W = layer.physical()[0]
    r, f = W[:layer.width, a:b], W[:layer.width, layer.d_in + a:layer.d_in + b]
    return float(((r - f) / (r + f)).abs().mean())


# ------------------------------------------------------------------------------------ runs
def run(arm, seed):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    start = c2c.loop_radius(make(TASK, arm, seed), TASK)
    net, log, seconds = c2.train_copy(TASK, arm, seed, UPDATES, maker=make)
    res = dict(task=TASK, arm=arm, seed=seed, updates=UPDATES, trained=trained_numbers(net), widths=list(net.widths),
               start=start, end=c2c.loop_radius(net, TASK), bands=cs.bench(net, TASK),
               bands_cut=cs.bench(net, TASK, cut=True), long=c2b.long_test(net, TASK), log=log, seconds=seconds)
    (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(res, indent=1))
    print(f"[{arm} s{seed}] start {start} bands {res['bands']} loop cut {res['bands_cut']} long {res['long']}", flush=True)


def run_all(jobs):
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    todo = [r for r in PLAN if not (OUT / f"{r[0]}_s{r[1]}.json").exists()]
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {jobs} at a time", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live, bad = [], 0
    while todo or live:
        while todo and len(live) < jobs:
            a, s = todo.pop(0)
            log = open(OUT / "logs" / f"{a}_s{s}.log", "w")
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_state2g.py"), "run", "--arm", a, "--seed", str(s)]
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


def digest():
    res = {}
    for p in sorted(OUT.glob("*_s*.json")):
        r = json.loads(p.read_text())
        res[(r["arm"], r["seed"])] = r
    lines = ["CS2g (circuit_state2g.py; pass_marks_cs2g_freedoms.txt): which of our cell's freedoms keeps it from the "
             "cups game?",
             f"Per cent of beats with the right state, by band of beats, on {cs.B_TEST} fresh streams of {cs.T_TEST} "
             f"beats (bench seed {cs.BENCH_SEED}); CS1's cups game; {UPDATES} updates of CS1's practice.",
             "'start', 'end': how much of what the loop holds survives one beat (spectral radius), before and after "
             "practice. 'cut': the loop cut, beats 129-256.",
             f"'long': {cs.B_TEST} fresh streams of {c2b.LONG_T} beats, per cent right on beats "
             f"{c2b.LONG_T // 2 + 1}-{c2b.LONG_T}; 'whole': streams right on every beat. 'trained': numbers that practice "
             "changes.",
             "",
             "arm seed trained  start    end   1-32  33-64 65-128 129-256     cut    loss <0.05 at    long whole s/update  what"]
    for key in PLAN:
        if key not in res:
            continue
        r = res[key]
        a, s = key
        b = r["bands"]
        fu = c2.first_under(r["log"])
        lines.append(f"{a:3s} {s:4d} {r['trained']:7,d} {r['start']['radius']:6.3f} {r['end']['radius']:6.3f} "
                     f"{b['1-32']:6.2f} {b['33-64']:6.2f} {b['65-128']:6.2f} {b[FAR]:7.2f} {r['bands_cut'][FAR]:7.2f} "
                     f"{r['log'][-1]['loss']:7.4f} {(str(fu) if fu else '-'):>8s} {r['long']['late_pct']:7.2f} "
                     f"{r['long']['perfect_streams']:5d} {r['seconds'] / r['updates']:8.3f}  {NAMES[a]}")
    lines += ["", "MARKS (each on every one of seeds 1-3; at least 90% on beats 129-256)"]
    for m, a in (("M1", "K1"), ("M2", "K2"), ("M12", "K12"), ("M3", "K3")):
        v = [res[(a, s)]["bands"][FAR] for s in SEEDS if (a, s) in res]
        word = "not all seeds in" if len(v) < len(SEEDS) else "PASS" if all(x >= 90.0 for x in v) else "FAIL"
        lines.append(f"  {m:3s} {a} ({NAMES[a]}), FAR {v}: {word} ({sum(x >= 90.0 for x in v)} of {len(v)} seeds at "
                     "90% or more)")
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
    X = torch.from_numpy(cs.streams(TASK, 8, 12, rng)[0])
    nets = {a: make(TASK, a, 1) for a in ARMS}
    f1 = c2f.make(TASK, "F1", 1)
    with torch.no_grad():
        z = {a: nets[a](X) for a in ARMS}
        zf = f1(X)
    say("1. K1 is F1 value for value at the start; only its gate numbers are held", torch.equal(z["K1"], zf)
        and not nets["K1"].gate_a[2].requires_grad and nets["K1"].gate_a[0].requires_grad)
    say("2. K3 at the start gives K12's answers: the kept link writes the same conductances and the same gates",
        torch.allclose(z["K3"], z["K12"], atol=2e-4), f"largest difference {(z['K3'] - z['K12']).abs().max().item():.1e}")
    say("3. K2 and K12 start from the same links; K2's gates are trained and K12's are not",
        torch.equal(z["K2"], z["K12"]) and nets["K2"].gate_a[2].requires_grad and not nets["K12"].gate_a[2].requires_grad)
    st = {a: sign_strength(*spans(nets[a])[0]) for a in ARMS}
    st["F1"] = sign_strength(*spans(f1)[0])
    say("4. the signed start is strongly signed and F1's is not (mean size of t over the looped layer's links)",
        st["F1"] < 0.3 and all(st[a] > 0.45 for a in ("K2", "K12", "K3")), f"{ {k: round(v, 3) for k, v in st.items()} }")
    off = []
    for a in ARMS:
        net = nets[a]
        with torch.no_grad():
            WA, WC, WO = (layer.physical()[0] for layer in (net.layers[0], net.layers[1], net.Lout))
        dA, dC, NC = net.layers[0].d_in, net.layers[1].d_in, net.NC
        off.append(float(WA[:, NC:dA].abs().sum() + WA[:, dA + NC:].abs().sum() + WC[:, :NC].abs().sum()
                         + WC[:, dC:dC + NC].abs().sum() + WO[:, :NC + N_IN].abs().sum()
                         + WO[:, dC:dC + NC + N_IN].abs().sum()))
    say("5. the three sets of switched-off links carry no conductance in any arm", all(v == 0.0 for v in off))
    Xb, yb, _ = cs.streams(TASK, 16, 16, rng)
    fine = True
    for a in ARMS:
        net = make(TASK, a, 2)
        loss = F.cross_entropy(net(torch.from_numpy(Xb)).reshape(-1, 3), torch.from_numpy(yb).reshape(-1))
        loss.backward()
        fine &= all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        if a in ("K1", "K12", "K3"):
            fine &= net.gate_a[2].grad is None and net.gate_b[1].grad is None
        if a == "K3":
            fine &= net.layers[1].base.w_up.grad is None and net.layers[1].pair.grad.abs().sum().item() > 0
            fine &= net.sharp[1].grad is not None and net.sharp[1].grad.abs().sum().item() > 0
    say("6. one update is finite in every arm; held numbers get no learning signal; K3's g, t and sharpness do", fine)
    rad = {a: [c2c.loop_radius(make(TASK, a, s), TASK)["radius"] for s in SEEDS] for a in ARMS}
    say("7. starting loop strength between 0.3 and 1.5 in every arm and seed", all(0.3 < r < 1.5 for v in rad.values()
                                                                                   for r in v), f"{rad}")
    cnt = {a: trained_numbers(nets[a]) for a in ARMS}
    cnt["F1"] = trained_numbers(f1)
    say("8. trained numbers: K2 as F1; K1 and K12 less the held gates; K3 about three quarters",
        cnt["K2"] == cnt["F1"] and cnt["K1"] == cnt["K12"] < cnt["F1"] and 0.70 < cnt["K3"] / cnt["F1"] < 0.80,
        f"{cnt}")
    with torch.no_grad():
        again = make(TASK, "K3", 1)(X)
    say("9. 12 planned runs, none twice; K3 is the same every time it is made", len(PLAN) == 12 and len(set(PLAN)) == 12
        and torch.equal(again, z["K3"]))
    torch.set_num_threads(1)
    for arm in ("K1", "K3"):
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
        print(f"  timing {arm}: {dt:.3f} s an update on one thread ({dt * UPDATES / 60:.0f} min for {UPDATES})", flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.arm, a.seed)
    elif a.cmd == "all":
        run_all(a.jobs)
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
