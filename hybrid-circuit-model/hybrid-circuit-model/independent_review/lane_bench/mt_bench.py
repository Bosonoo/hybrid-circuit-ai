"""MT: does the circuit learn arithmetic or time better than a GRU of the same size? (13-14 December 2026)
Pass marks and predictions, written before this script ran: pass_marks_mt_maths_time.txt.

The owner asked (13 December) whether the circuit might have an advantage in learning maths and, in particular, time.
This trains both networks from scratch on one stream of 20 ms ticks holding three tasks, and tests each:
  ADD   "a+b=" then the sum and a line break; a and b of 1-3 digits. Also reported: 4-digit sums (never practised).
  DUR   "s", then k silent ticks (k = 5, 10, ..., 100: 0.1 to 2 s), then "?": say the number of 5-tick units (1-20).
        Also reported: k = 105-150 (never practised).
  WAIT  "w" and a digit n (1-9): say "!" exactly 10n ticks after the digit (0.2-1.8 s), nothing in between.
A silent tick carries no input at all (zero current into every input node of the circuit; a zero input vector for the
GRU). The target of a tick after which nothing comes is "_" ("nothing yet"), so the networks learn when to speak.

Arms (seeds 1 and 2), imported unchanged and fed through a silence-aware one-hot:
  L2   scaling_check.py's L2LM (four of layered.py's two-gate conductance layers; width 262, about 2.07M numbers),
       S drawn from {2, 4} each update, lr 0.02, bf16 matmuls
  GRU  lang/baselines.py's GRULM (one layer), matched in size by matched_hidden, lr 0.002
Training: 4,000 updates of 64 windows x 512 ticks (episodes back to back with 1-10 silent ticks between), Adam on the
usual cosine schedule, gradients clipped at 1, state reset each window. Tests: 500 cases a task, greedy, from rest.

usage (from lane_bench/):
  python -I -B -u mt_bench.py check
  python -I -B -u mt_bench.py run --arm L2 --seed 1
  python -I -B -u mt_bench.py digest
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scaling_check as sc  # noqa: E402  (first: through layered and answer it puts the project on the path)
import lang.baselines as bl  # noqa: E402
import talk  # noqa: E402


class _SilentOneHot:
    """torch.nn.functional, except that one_hot of a negative id (a silent tick) is all zeros."""

    def __getattr__(self, k):
        return getattr(TF, k)

    @staticmethod
    def one_hot(x, n):
        return TF.one_hot(x.clamp(min=0), n) * (x >= 0).long()[..., None]


sc.F = _SilentOneHot()          # L2LM.forward_seq reads its module's F when it runs
bl.F = _SilentOneHot()          # GRULM.forward too

OUT = HERE / "results" / "maths_time"
SYMS = "0123456789+=s?w!\n_"
IX = {c: i for i, c in enumerate(SYMS)}
V = len(SYMS)
NOTHING = IX["_"]
SIL = -1
B, T = 64, 512
UPDATES = 4000
N_TEST = 500
WIDTH = 262


def enc(s):
    return [IX[c] for c in s]


def episode(rng):
    """One episode's input ticks (ids, SIL for silence) and its kind."""
    r = rng.random()
    if r < 0.4:
        a, b = (int(rng.integers(0, 10 ** int(rng.integers(1, 4)))) for _ in range(2))
        return enc(f"{a}+{b}={a + b}\n"), "add"
    if r < 0.7:
        k = 5 * int(rng.integers(1, 21))
        return enc("s") + [SIL] * k + enc(f"?{k // 5}\n"), "dur"
    n = int(rng.integers(1, 10))
    return enc(f"w{n}") + [SIL] * (10 * n - 1) + enc("!\n"), "wait"


def window(rng):
    xs = enc("\n")
    while len(xs) < T + 1:
        xs += [SIL] * int(rng.integers(1, 11))
        e, _ = episode(rng)
        xs += e
    xs = np.array(xs[:T + 1], dtype=np.int64)
    x, nxt = xs[:-1], xs[1:]
    y = np.where(nxt >= 0, nxt, NOTHING)
    return x, y


def batch(seed, u):
    rng = np.random.default_rng(seed * 1_000_003 + u)
    xy = [window(rng) for _ in range(B)]
    return np.stack([a for a, _ in xy]), np.stack([b for _, b in xy])


def build(arm, dev, seed):
    if arm == "L2":
        net = sc.L2LM(V, seed=seed, dev=dev, width=WIDTH, matmul_dtype=torch.bfloat16)
        return net, net.active_trainable_count(), 0.02
    n_ref = sc.L2LM(V, seed=1, dev="cpu", width=WIDTH).active_trainable_count()
    torch.manual_seed(seed)
    net = bl.GRULM(V, bl.matched_hidden(V, n_ref)).to(dev)
    return net, sum(p.numel() for p in net.parameters()), 0.002


class Runner:
    """One tick at a time (or a whole window) for either network, with carried state."""

    def __init__(self, arm, net, Bn, dev, S=4):
        self.arm, self.net, self.dev, self.S = arm, net, dev, S
        self.st = net.start(Bn) if arm == "L2" else None

    @torch.no_grad()
    def feed(self, x):
        """x: (B, t) ids; returns logits after the last tick."""
        if self.arm == "L2":
            lg, self.st = self.net.forward_seq(x, self.st, self.S, talk.CHAR_S / self.S, ckpt=False)
        else:
            lg, self.st = self.net(x, self.st)
        return lg[:, -1].float()


def by_length(prompts, run):
    """Runs prompts of equal length together from rest (no padding, so no row hears silence it would not have heard
    in practice); run(ids tensor) -> list of outputs. Returns outputs in the prompts' order."""
    out = [None] * len(prompts)
    groups = {}
    for i, p in enumerate(prompts):
        groups.setdefault(len(p), []).append(i)
    for idx in groups.values():
        res = run(np.array([prompts[i] for i in idx], dtype=np.int64))
        for i, r in zip(idx, res):
            out[i] = r
    return out


@torch.no_grad()
def say_until_nl(rn, lg, n_max=6):
    """Greedy: each said symbol is heard; stops at a line break or after n_max symbols."""
    Bn = lg.shape[0]
    out = [[] for _ in range(Bn)]
    done = torch.zeros(Bn, dtype=torch.bool, device=lg.device)
    for _ in range(n_max):
        ch = lg.argmax(-1)
        for i in range(Bn):
            if not done[i]:
                out[i].append(SYMS[int(ch[i])])
        done = done | (ch == IX["\n"]) | (ch == NOTHING)
        if bool(done.all()):
            break
        feed = torch.where(done, torch.full_like(ch, SIL), ch)
        lg = rn.feed(feed[:, None])
    return ["".join(o).split("\n")[0].replace("_", "") for o in out]


@torch.no_grad()
def tests(arm, net, dev, seed):
    rng = np.random.default_rng(424_242 + seed)
    res = {}

    def answer(ids, n_max):
        rn = Runner(arm, net, len(ids), dev)
        return say_until_nl(rn, rn.feed(torch.from_numpy(ids).to(dev)), n_max)
    for name, lo, hi in (("ADD", 1, 4), ("ADD4", 4, 5)):
        probs = []
        for _ in range(N_TEST):
            if lo == 4:
                probs.append((int(rng.integers(1000, 10000)), int(rng.integers(1000, 10000))))
            else:
                probs.append(tuple(int(rng.integers(0, 10 ** int(rng.integers(lo, hi)))) for _ in range(2)))
        said = by_length([enc(f"\n{a}+{b}=") for a, b in probs], lambda ids: answer(ids, 6))
        res[name] = round(100.0 * float(np.mean([s == str(a + b) for s, (a, b) in zip(said, probs)])), 2)
    for name, ks in (("DUR", [5 * i for i in range(1, 21)]), ("DUR_long", [5 * i for i in range(21, 31)])):
        cases = [ks[i % len(ks)] for i in range(N_TEST)]
        said = by_length([enc("\ns") + [SIL] * k + enc("?") for k in cases], lambda ids: answer(ids, 3))
        ok = [s == str(k // 5) for s, k in zip(said, cases)]
        res[name] = round(100.0 * float(np.mean(ok)), 2)
        near = [s.isdigit() and abs(int(s) - k // 5) <= 1 for s, k in zip(said, cases)]
        res[name + "_within1"] = round(100.0 * float(np.mean(near)), 2)
    cases = [1 + (i % 9) for i in range(N_TEST)]
    rn = Runner(arm, net, N_TEST, dev)
    lg = rn.feed(torch.tensor([enc(f"\nw{n}") for n in cases], dtype=torch.long, device=dev))
    rang = np.full(N_TEST, -1)
    for j in range(1, 115):                     # lg now predicts tick j after the digit
        hit = (lg.argmax(-1) == IX["!"]).cpu().numpy() & (rang < 0)
        rang[hit] = j
        if (rang >= 0).all():
            break
        lg = rn.feed(torch.full((N_TEST, 1), SIL, dtype=torch.long, device=dev))
    err = np.array([(r - 10 * n) if r >= 0 else 999 for r, n in zip(rang, cases)])
    res["WAIT"] = round(100.0 * float(np.mean(np.abs(err) <= 1)), 2)
    res["WAIT_exact"] = round(100.0 * float(np.mean(err == 0)), 2)
    res["WAIT_never"] = round(100.0 * float(np.mean(rang < 0)), 2)
    by_n = {}
    for n in range(1, 10):
        e = err[np.array(cases) == n]
        by_n[str(n)] = round(100.0 * float(np.mean(np.abs(e) <= 1)), 1)
    res["WAIT_by_n"] = by_n
    return res


def train(arm, seed, dev, updates=UPDATES):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    net, n_par, lr0 = build(arm, dev, seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    pick = np.random.default_rng(seed + 7).integers(0, 2, updates + 1)
    print(f"{time.strftime('%H:%M:%S')} MT {arm} s{seed}: {n_par:,} numbers, {updates} updates of {B} x {T} ticks, "
          f"lr {lr0}", flush=True)
    log, recent, t0 = [], [], time.perf_counter()
    for u in range(updates):
        x, y = (torch.from_numpy(a).to(dev) for a in batch(seed, u))
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        opt.zero_grad(set_to_none=True)
        if arm == "L2":
            S = (2, 4)[int(pick[u])]
            lg, _ = net.forward_seq(x, net.start(B), S, talk.CHAR_S / S, ckpt=True)
        else:
            lg, _ = net(x, None)
        loss = TF.cross_entropy(lg.reshape(-1, V).float(), y.reshape(-1)) / math.log(2.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        recent.append(float(loss.detach()))
        if (u + 1) % 250 == 0 or u + 1 == updates:
            log.append(dict(update=u + 1, bits=round(float(np.mean(recent)), 5)))
            print(f"{time.strftime('%H:%M:%S')} MT {arm} s{seed} update {u + 1:5d}/{updates}  {np.mean(recent):.5f} "
                  f"bits/tick  {(time.perf_counter() - t0) / (u + 1):.3f} s/update", flush=True)
            recent = []
        if (u + 1) in (1000, 2000) or u + 1 == updates:
            r = tests(arm, net, dev, seed)
            log[-1]["tests"] = r
            print(f"  tests at {u + 1}: {json.dumps({k: v for k, v in r.items() if k != 'WAIT_by_n'})}", flush=True)
    out = dict(arm=arm, seed=seed, params=n_par, lr=lr0, updates=updates, seconds=round(time.perf_counter() - t0, 1),
               tests=log[-1]["tests"], log=log)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(out, indent=1))
    print(f"FINAL {arm} s{seed}: {json.dumps(out['tests'])}\nexit=0", flush=True)
    return 0


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    x, y = batch(1, 0)
    sil = (x == SIL)
    nxt_sil = sil[:, 1:]
    targets_ok = bool(((y[:, :-1] == NOTHING) == nxt_sil).all()) and bool((y[:, :-1][~nxt_sil] == x[:, 1:][~nxt_sil]).all())
    say("1. windows: silent ticks have no input; a tick's target is the next tick's symbol, or 'nothing' before silence",
        x.shape == (B, T) and targets_ok and 0.3 < sil.mean() < 0.95, f"(silent {100 * sil.mean():.1f}% of ticks)")
    rng = np.random.default_rng(5)
    kinds = [episode(rng) for _ in range(3000)]
    w = [e for e, k in kinds if k == "wait"]
    w_ok = all(len(e) == 2 + (10 * int(SYMS[e[1]]) - 1) + 2 and e[1 + 10 * int(SYMS[e[1]])] == IX["!"] for e in w)
    d = [e for e, k in kinds if k == "dur"]

    def dur_ok(e):
        k = sum(1 for c in e if c == SIL)
        tail = "".join(SYMS[c] for c in e[k + 1:])
        return e[0] == IX["s"] and all(c == SIL for c in e[1:k + 1]) and tail == f"?{k // 5}\n" and k % 5 == 0
    d_ok = all(dur_ok(e) for e in d)
    say("2. WAIT episodes ring exactly 10n ticks after the digit; DUR and ADD episodes are well formed",
        w_ok and d_ok and len(w) > 500, f"({sum(k == 'add' for _, k in kinds)} add, {len(d)} dur, {len(w)} wait)")
    oh = sc.F.one_hot(torch.tensor([[3, -1, 5]]), V)
    say("3. a silent tick's one-hot is all zeros, others as before", int(oh[0, 1].sum()) == 0 and
        int(oh[0, 0, 3]) == 1 and int(oh[0, 2, 5]) == 1)
    for arm in ("L2", "GRU"):
        net, n_par, lr0 = build(arm, dev, 1)
        if arm == "L2":                        # fp32 matmuls here, so the comparison is not blurred by bf16 rounding
            net = sc.L2LM(V, seed=1, dev=dev, width=WIDTH)
        xb, yb = (torch.from_numpy(a[:8]).to(dev) for a in (x, y))
        if arm == "L2":
            lg, _ = net.forward_seq(xb, net.start(8), 2, talk.CHAR_S / 2, ckpt=False)
            rn = Runner(arm, net, 8, dev, S=2)
        else:
            lg, _ = net(xb, None)
            rn = Runner(arm, net, 8, dev)
        step = torch.cat([rn.feed(xb[:, t:t + 1])[:, None] for t in range(64)], 1)
        d = float((step - lg[:, :64].float()).abs().max())
        say(f"4. {arm}: tick-by-tick stepping equals the whole-window forward ({n_par:,} numbers)", d < 1e-3,
            f"(largest difference {d:.2e})")
    if dev == "cuda":
        for arm in ("L2", "GRU"):
            net, _, _ = build(arm, dev, 1)
            r = tests(arm, net, dev, 1)
            say(f"5. {arm}: the tests run on an untrained network", all(k in r for k in ("ADD", "DUR", "WAIT")),
                f"({json.dumps({k: v for k, v in r.items() if k != 'WAIT_by_n'})})")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def digest():
    rows = {}
    for f in sorted(OUT.glob("*_s*.json")):
        r = json.loads(f.read_text())
        rows[(r["arm"], r["seed"])] = r
    keys = ("ADD", "ADD4", "DUR", "DUR_within1", "DUR_long", "WAIT", "WAIT_exact", "WAIT_never")
    L = ["MT, MATHS AND TIME (mt_bench.py; pass_marks_mt_maths_time.txt): L2 (scaling_check.py's L2LM, width 262) and "
         "the matched one-layer GRU, from scratch, 4,000 updates of 64 x 512 ticks; 500 cases a test, greedy.",
         f"{'arm':4s} {'seed':>4s} " + " ".join(f"{k:>11s}" for k in keys)]
    for (arm, seed), r in sorted(rows.items()):
        L.append(f"{arm:4s} {seed:4d} " + " ".join(f"{r['tests'][k]:11.2f}" for k in keys))
    for (arm, seed), r in sorted(rows.items()):
        L.append(f"   {arm} s{seed} WAIT by n (within 1 tick): {r['tests']['WAIT_by_n']}")

    def get(arm, k):
        return [rows[(arm, s)]["tests"][k] for s in (1, 2) if (arm, s) in rows]
    if all((a, s) in rows for a in ("L2", "GRU") for s in (1, 2)):
        for k, nm, pred in (("ADD", "MT1 (sums: the GRU at least 5 points above L2 on both seeds)", 60),
                            ("DUR", "MT2 (how long was the pause: L2 at least 10 points above the GRU on both seeds)", 30),
                            ("WAIT", "MT3 (say it after n x 0.2 s: L2 at least 10 points above the GRU on both seeds)", 30)):
            l2, gr = get("L2", k), get("GRU", k)
            if k == "ADD":
                res = all(g >= l + 5 for g, l in zip(gr, l2))
            else:
                res = all(l >= g + 10 for g, l in zip(gr, l2))
            L.append(f"{nm}: {'YES' if res else 'NO'} (L2 {l2}, GRU {gr}; prediction {pred}%)")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--arm", default="L2", choices=("L2", "GRU"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=UPDATES)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        return digest()
    return train(o.arm, o.seed, dev, o.updates)


if __name__ == "__main__":
    sys.exit(main())
