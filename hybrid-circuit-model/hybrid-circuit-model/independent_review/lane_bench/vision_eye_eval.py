"""V9: eval-only tests of Y8's eye-and-pointer networks (13 December 2026).
Marks and predictions, written before this script existed: pass_marks_v9_eye_eval.txt (2:40 am).

Part 1, keeping still: when, and after what, the network says "move" in quiet stretches; and decision rules on its
  move line: R0 (logit > 0, as trained), R0.5, R1, R2 (logit above 0.5, 1 or 2), D2, D3 (start only after 2 or 3
  ticks in a row above 0; keep moving while above 0). The rule is chosen on validation streams (bench seed 8) and
  judged on fresh ones (bench seeds 9, 10 and 11).
Part 2, real screen rates: the pet ticks every 20 ms but sees a new frame only every 2nd (E25) or 4th (E12) tick, or
  loses a fifth of its frames (DROP20), or sees every frame 1 or 2 ticks late (LAT1, LAT2). The eye is cut from the
  frame it sees, around where its pointer is now; the hand sense is current.
The bench is vision_eye.py's run_bench with these hooks added (the check proves that with R0 and every frame on time
it gives exactly run_bench's numbers).

usage (from lane_bench/):
  python -I -B -u vision_eye_eval.py check
  python -I -B -u vision_eye_eval.py bench --net 1 --rules R0 R1 --conds E50 --bench-seeds 8
  python -I -B -u vision_eye_eval.py choose
  python -I -B -u vision_eye_eval.py digest
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vision_eye as ve  # noqa: E402

OUT = HERE / "results" / "eye_eval"
RULES = ("R0", "R0.5", "R1", "R2", "D2", "D3")
CONDS = ("E50", "E25", "E12", "DROP20", "LAT1", "LAT2")
VAL_SEEDS = (8,)
TEST_SEEDS = (9, 10, 11)
PER_SEED = 200
T_BENCH = 1500
NETS = (1, 2, 3)


# ------------------------------------------------------------------------------------ the decision rules
class Rule:
    """The decision on the move line, per stream, tick by tick."""

    def __init__(self, name, B):
        assert name in RULES, name
        self.name = name
        self.run = np.zeros(B, dtype=np.int64)      # ticks in a row with the logit above 0, this one included
        self.moving = np.zeros(B, dtype=bool)

    def __call__(self, logit):
        logit = np.asarray(logit, dtype=np.float64)
        pos = logit > 0
        self.run = np.where(pos, self.run + 1, 0)
        if self.name == "R0":
            m = pos
        elif self.name[0] == "R":
            m = logit > float(self.name[1:])
        else:
            m = np.where(self.moving, pos, self.run >= int(self.name[1:]))
        self.moving = m
        return m


# ------------------------------------------------------------------------------------ what the pet sees
class Frames:
    """Each tick: the frames rendered now (B, S, S) in, the frames the pet sees out."""

    def __init__(self, cond, rng=None):
        assert cond in CONDS, cond
        self.cond, self.rng = cond, rng
        self.t, self.last, self.hist = 0, None, []

    def __call__(self, now):
        c, t = self.cond, self.t
        self.t += 1
        if c in ("LAT1", "LAT2"):
            d = int(c[3])
            self.hist = (self.hist + [now])[-(d + 1):]
            shown = self.hist[0]                 # d ticks old once there is that much history; the oldest before
        elif self.last is None or c == "E50":
            shown = now
        elif c == "E25":
            shown = now if t % 2 == 0 else self.last
        elif c == "E12":
            shown = now if t % 4 == 0 else self.last
        else:                                    # DROP20
            lost = self.rng.random(now.shape[0]) < 0.2
            shown = np.where(lost[:, None, None], self.last, now)
        self.last = shown
        return shown


# ------------------------------------------------------------------------------------ the bench
def logit_policy(net, dev, B):
    """The network's move logit and velocity each tick (vision_eye.net_policy without the decision)."""
    h = [torch.zeros(1, B, ve.H, device=dev)]

    @torch.no_grad()
    def policy(frames, on, off, worlds):
        x = torch.from_numpy(ve.inputs(net.arm, frames, on, off, worlds)).to(dev)[:, None]
        lm, v, g, h[0] = net(x, h[0])
        return lm[:, 0].double().cpu().numpy(), v[:, 0].double().cpu().numpy()
    return policy


def _stretch(start, began):
    return dict(start=start, quiet=True, began=began, distracts=0, travel=0.0)


def bench(policy, arm, streams, rule="R0", cond="E50", T=T_BENCH, drop_seed=0):
    """Closed loop from blank on the given (bench seed, stream) pairs. policy(frames, on, off, worlds) -> (logit (B,),
    v (B, 2)). Returns vision_eye.run_bench's numbers plus the diagnosis of quiet stretches broken by a move."""
    B = len(streams)
    worlds = [ve.World(np.random.default_rng([s, 99, b]), arm) for s, b in streams]
    retina = ve.PRetina(B)
    for b, w in enumerate(worlds):
        retina.reset(b, w.render())
    see = Frames(cond, np.random.default_rng([77, drop_seed]))
    decide = Rule(rule, B)
    targets, cur = [], [None] * B
    stretch = [_stretch(0, "power_on") if w.target is None else None for w in worlds]
    stretches = []
    last_ev = [("power_on", 0)] * B
    for b, w in enumerate(worlds):
        if w.target is not None:
            cur[b] = dict(t0=0, hit=None, power_on=True, start=w.pos.copy(), length=0.0, stop=[])
    for t in range(T):
        frames = see(np.stack([w.render() for w in worlds]))
        on, off = retina(frames)
        logit, v = policy(frames, on, off, worlds)
        mv = decide(logit)
        for b, w in enumerate(worlds):
            st = stretch[b]
            if st is not None:
                if mv[b] and st["quiet"]:
                    st.update(quiet=False, first=t - st["start"], after=last_ev[b][0], after_age=t - last_ev[b][1],
                              logit=float(logit[b]), bout=0, in_bout=True)
                if not st["quiet"] and st["in_bout"]:
                    if mv[b]:
                        st["bout"] += 1
                    else:
                        st["in_bout"] = False
            before = w.pos.copy()
            w.step(bool(mv[b]), v[b], None, practice=False)
            if st is not None:
                st["travel"] += float(np.linalg.norm(w.pos - before))
                if w.event == "distract":
                    st["distracts"] += 1
            c = cur[b]
            if c is not None:
                c["length"] += float(np.linalg.norm(w.pos - before))
                if w.event == "hit":
                    c["hit"] = t + 1 - c["t0"]
                    c["direct"] = float(np.linalg.norm(w.pos - c["start"])) / max(c["length"], 1e-6)
                if w.phase == "hold" and w.target is not None:
                    c["stop"].append(float(np.linalg.norm(w.centre() - w.pos)))
            if w.event == "target":
                if stretch[b] is not None:
                    stretches.append(stretch[b])
                    stretch[b] = None
                cur[b] = dict(t0=t + 1, hit=None, power_on=False, start=w.pos.copy(), length=0.0, stop=[])
            elif w.event in ("target_gone", "target_missed"):
                targets.append(cur[b])
                cur[b] = None
                stretch[b] = _stretch(t + 1, w.event)
            if w.event is not None:
                last_ev[b] = (w.event, t + 1)
    for b in range(B):
        if stretch[b] is not None and T - stretch[b]["start"] >= 50:
            stretches.append(stretch[b])
        if cur[b] is not None and (cur[b]["hit"] is not None or T - cur[b]["t0"] >= 100):
            targets.append(cur[b])

    def hits(ts):
        return [c for c in ts if c["hit"] is not None and c["hit"] <= 100]

    later = [c for c in targets if not c["power_on"]]
    first = [c for c in targets if c["power_on"]]
    times = [c["hit"] * 20 for c in hits(later)]
    direct = [c["direct"] for c in hits(later) if "direct" in c]
    stops = [float(np.mean(c["stop"])) for c in hits(later) if c["stop"]]
    pct = lambda n, d: round(100.0 * n / d, 2) if d else None  # noqa: E731
    mean = lambda xs: round(float(np.mean(xs)), 3) if xs else None  # noqa: E731
    med = lambda xs: round(float(np.median(xs)), 3) if xs else None  # noqa: E731
    res = dict(
        V2_hit_within_2s_pct=pct(len(hits(later)), len(later)), V2_targets=len(later),
        V2_median_ms=float(np.median(times)) if times else None, V2_directness=mean(direct),
        stop_err_median_px=round(float(np.median(stops)), 3) if stops else None, stop_err_mean_px=mean(stops),
        V2s_hit_within_2s_pct=pct(len(hits(first)), len(first)), V2s_targets=len(first),
        V3_quiet_pct=pct(sum(s["quiet"] for s in stretches), len(stretches)), V3_stretches=len(stretches))
    broken = [s for s in stretches if not s["quiet"]]
    bins = [(0, 4), (5, 24), (25, 99), (100, 10**9)]
    diag = dict(
        broken=len(broken),
        after={k: sum(s["after"] == k for s in broken) for k in ("target_gone", "target_missed", "distract",
                                                                 "power_on")},
        first_tick={f"{a}-{b}" if b < 10**9 else f"{a}+": sum(a <= s["first"] <= b for s in broken)
                    for a, b in bins},
        after_age_median_ticks=med([s["after_age"] for s in broken]),
        logit_at_first_median=med([s["logit"] for s in broken]),
        bout_median_ticks=med([s["bout"] for s in broken]),
        travel_median_px_broken=med([s["travel"] for s in broken]),
        travel_mean_px_quiet=mean([s["travel"] for s in stretches if s["quiet"]]),
        broken_pct_by_began={k: pct(sum(not s["quiet"] for s in stretches if s["began"] == k),
                                    sum(s["began"] == k for s in stretches))
                             for k in ("target_gone", "target_missed", "power_on")},
        broken_pct_with_distract=pct(sum(not s["quiet"] for s in stretches if s["distracts"]),
                                     sum(1 for s in stretches if s["distracts"])),
        broken_pct_without_distract=pct(sum(not s["quiet"] for s in stretches if not s["distracts"]),
                                        sum(1 for s in stretches if not s["distracts"])))
    res["diag"] = diag
    return res


STD_KEYS = ("V2_hit_within_2s_pct", "V2_targets", "V2_median_ms", "V2_directness", "stop_err_median_px",
            "stop_err_mean_px", "V2s_hit_within_2s_pct", "V2s_targets", "V3_quiet_pct", "V3_stretches")


# ------------------------------------------------------------------------------------ networks and runs
def load_net(arm, seed, dev):
    saved = torch.load(ve.ckpt_path(arm, seed), map_location=dev, weights_only=False)
    net = ve.EyeNet(arm, seed).to(dev)
    net.load_state_dict(saved["model"])
    net.eval()
    return net


def split_of(seeds):
    return "val" if tuple(seeds) == VAL_SEEDS else ("test" if tuple(seeds) == TEST_SEEDS else
                                                     "seeds_" + "_".join(str(s) for s in seeds))


def run(arm, net_seed, rules, conds, seeds, dev, out=None):
    out = out or OUT
    net = load_net(arm, net_seed, dev)
    streams = [(s, b) for s in seeds for b in range(PER_SEED)]
    split = split_of(seeds)
    (out / split).mkdir(parents=True, exist_ok=True)
    for rule in rules:
        for cond in conds:
            t0 = time.perf_counter()
            res = bench(logit_policy(net, dev, len(streams)), arm, streams, rule, cond,
                        drop_seed=1000 * net_seed + seeds[0])
            res.update(arm=arm, net_seed=net_seed, rule=rule, cond=cond, bench_seeds=list(seeds),
                       streams=len(streams), run_seconds=round(time.perf_counter() - t0, 1))
            f = out / split / f"{arm}_s{net_seed}_{rule}_{cond}.json"
            f.write_text(json.dumps(res, indent=1))
            print(f"{time.strftime('%H:%M:%S')} [{arm} s{net_seed} {rule} {cond} {split}] "
                  f"V2 {res['V2_hit_within_2s_pct']}  stop {res['stop_err_median_px']}  V3 {res['V3_quiet_pct']}  "
                  f"V2s {res['V2s_hit_within_2s_pct']}  {res['V2_median_ms']} ms  ({res['run_seconds']} s)",
                  flush=True)


def load(split, arm, net_seed, rule, cond, out=None):
    f = (out or OUT) / split / f"{arm}_s{net_seed}_{rule}_{cond}.json"
    return json.loads(f.read_text()) if f.exists() else None


def choose(out=None):
    """1c: among rules where every network keeps V2 >= 92 and stop <= 0.9 px on validation, the highest lowest V3."""
    out = out or OUT
    table, ok_rules = {}, []
    for rule in RULES:
        rows = [load("val", "PF", s, rule, "E50", out) for s in NETS]
        if any(r is None for r in rows):
            raise SystemExit(f"missing validation file for {rule}")
        table[rule] = [dict(V2=r["V2_hit_within_2s_pct"], stop=r["stop_err_median_px"], V3=r["V3_quiet_pct"],
                            ms=r["V2_median_ms"]) for r in rows]
        if all(x["V2"] is not None and x["V2"] >= 92.0 and x["stop"] is not None and x["stop"] <= 0.9
               for x in table[rule]):
            ok_rules.append(rule)
    best = None
    for rule in ok_rules:                                     # in list order, so ties go to the earlier rule
        low = min(x["V3"] for x in table[rule])
        if best is None or low > best[1]:
            best = (rule, low)
    choice = dict(rule=best[0] if best else "R0", lowest_V3=best[1] if best else None, eligible=ok_rules,
                  table=table, note=None if best else "no rule eligible; R0 kept")
    (out / "choice.json").write_text(json.dumps(choice, indent=1))
    print(json.dumps(choice, indent=1), flush=True)
    return choice


def digest(out=None):
    out = out or OUT
    choice = json.loads((out / "choice.json").read_text())
    rule = choice["rule"]
    L = ["V9, THE EYE AND POINTER, EVAL ONLY (vision_eye_eval.py; pass_marks_v9_eye_eval.txt). Y8's PF networks, "
         "unchanged; bench of vision_eye.py.",
         "",
         "PART 1a. Validation (bench seed 8, 200 streams a network), every rule, every frame on time:",
         "rule  | net 1: V2%  stop px  V3%   ms   | net 2: V2%  stop px  V3%   ms   | net 3: V2%  stop px  V3%   ms"]
    for r in RULES:
        L.append(f"{r:5s} | " + " | ".join(f"{x['V2']:6.2f}  {x['stop']:5.3f}   {x['V3']:6.2f} {x['ms']:5.0f}"
                                         for x in choice["table"][r]))
    L.append(f"Eligible (V2 >= 92 and stop <= 0.9 px on every network): {choice['eligible']}. Chosen: {rule} "
             f"(lowest V3 {choice['lowest_V3']}).")
    L += ["", "PART 1b. Fresh streams (bench seeds 9-11, 600 streams a network), every frame on time:",
          "net rule  | V2%    stop px  V3%    V2 median ms  directness  V2s%  | quiet stretches broken / all"]
    k1, k2 = [], []
    for s in NETS:
        rows = {}
        for r in dict.fromkeys(("R0", rule)):
            x = load("test", "PF", s, r, "E50", out)
            rows[r] = x
            L.append(f" {s}  {r:5s} | {x['V2_hit_within_2s_pct']:6.2f} {x['stop_err_median_px']:6.3f}   "
                     f"{x['V3_quiet_pct']:6.2f} {x['V2_median_ms']:8.1f}      {x['V2_directness']}       "
                     f"{x['V2s_hit_within_2s_pct']}  | {x['diag']['broken']} / {x['V3_stretches']}")
        c, b = rows[rule], rows["R0"]
        k1.append(c["V3_quiet_pct"] >= 90.0 and c["V2_hit_within_2s_pct"] >= 90.0 and c["stop_err_median_px"] <= 1.0)
        k2.append(c["V2_median_ms"] - b["V2_median_ms"] <= 40.0)
    L.append(f"K1 (with {rule}: V3 >= 90, V2 >= 90, stop <= 1.0 px): {'PASS' if all(k1) else 'FAIL'} {k1} "
             f"(prediction 60%)")
    L.append(f"K2 (with {rule}: median time to hit at most 40 ms over R0's): {'PASS' if all(k2) else 'FAIL'} {k2} "
             f"(prediction 75%)")
    L += ["", "PART 1a. Why it moves: quiet stretches broken by a move, as trained (R0), fresh streams:"]
    for s in NETS:
        d = load("test", "PF", s, "R0", "E50", out)["diag"]
        L.append(f" net {s}: {d['broken']} broken; after {d['after']}; first move at tick {d['first_tick']} of the "
                 f"stretch; median {d['after_age_median_ticks']} ticks after that event; logit at the first move "
                 f"{d['logit_at_first_median']}; moves {d['bout_median_ticks']} ticks in a row; travels "
                 f"{d['travel_median_px_broken']} px (quiet stretches: {d['travel_mean_px_quiet']} px); broken % by "
                 f"how the stretch began {d['broken_pct_by_began']}; with a window change in it "
                 f"{d['broken_pct_with_distract']}%, without {d['broken_pct_without_distract']}%")
    L += ["", f"PART 2. Real screen rates, fresh streams (600 a network), with {rule} (and R0 beside it):",
          "cond    net | rule   V2%    stop px  V3%    ms     | R0: V2%  stop px  V3%"]
    marks = {"E25": [], "DROP20": [], "LAT1": []}
    for cond in CONDS:
        for s in NETS:
            c = load("test", "PF", s, rule, cond, out)
            b = load("test", "PF", s, "R0", cond, out)
            if c is None or b is None:
                L.append(f"{cond:7s} {s}   | missing")
                continue
            L.append(f"{cond:7s} {s}   | {rule:5s} {c['V2_hit_within_2s_pct']:6.2f} {c['stop_err_median_px']}  "
                     f"{c['V3_quiet_pct']:6.2f} {c['V2_median_ms']}  | {b['V2_hit_within_2s_pct']:6.2f} "
                     f"{b['stop_err_median_px']}  {b['V3_quiet_pct']:6.2f}")
            if cond in marks:
                marks[cond].append(c["V2_hit_within_2s_pct"] >= 90.0 and c["stop_err_median_px"] is not None
                                   and c["stop_err_median_px"] <= 1.0)
    for cond, name, p in (("E25", "RS1 (25 frames a second)", 55), ("DROP20", "RS2 (a fifth of frames lost)", 55),
                          ("LAT1", "RS3 (frames a tick late)", 35)):
        m = marks[cond]
        L.append(f"{name}: V2 >= 90 and stop <= 1.0 px with {rule}: "
                 f"{'PASS' if (len(m) == 3 and all(m)) else 'FAIL'} {m} (prediction {p}%)")
    text = "\n".join(L) + "\n"
    (out / "digest.txt").write_text(text)
    print(text, flush=True)


# ------------------------------------------------------------------------------------ checks
def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    # 1. with R0 and every frame on time, exactly run_bench's numbers on the same streams
    net = load_net("PF", 1, dev)
    B, T = 24, 400
    a = ve.run_bench(ve.net_policy(net, dev, B), "PF", B=B, T=T, seed=7)
    b = bench(logit_policy(net, dev, B), "PF", [(7, i) for i in range(B)], "R0", "E50", T=T)
    same = all(a[k] == b[k] for k in STD_KEYS)
    say("1. R0 and every frame on time give run_bench's numbers exactly (PF s1, 24 streams x 400 ticks)", same,
        json.dumps({k: (a[k], b[k]) for k in STD_KEYS}))
    # 2. each rule as defined, on a made-up sequence of logits (one stream)
    seq = [-1.0, 0.3, 0.7, 1.5, 2.5, -0.1, 0.2, 0.4, 0.6, -2.0]
    want = {"R0": "FTTTTFTTTF", "R0.5": "FFTTTFFFTF", "R1": "FFFTTFFFFF", "R2": "FFFFTFFFFF",
            "D2": "FFTTTFFTTF", "D3": "FFFTTFFFTF"}
    for name in RULES:
        r = Rule(name, 1)
        got = "".join("T" if r(np.array([x]))[0] else "F" for x in seq)
        say(f"2. rule {name}", got == want[name], f"(got {got}, want {want[name]})")
    # 3. the frame conditions on frames filled with their tick number
    want = {"E50": [0, 1, 2, 3, 4, 5], "E25": [0, 0, 2, 2, 4, 4], "E12": [0, 0, 0, 0, 4, 4],
            "LAT1": [0, 0, 1, 2, 3, 4], "LAT2": [0, 0, 0, 1, 2, 3]}
    for cond, w in want.items():
        f = Frames(cond, np.random.default_rng(0))
        got = [int(f(np.full((2, 4, 4), float(t), dtype=np.float32))[0, 0, 0]) for t in range(6)]
        say(f"3. frames under {cond}", got == w, f"(got {got}, want {w})")
    f = Frames("DROP20", np.random.default_rng(5))
    prev, stale, n, valid = None, 0, 0, True
    for t in range(1000):
        sh = f(np.full((50, 2, 2), float(t), dtype=np.float32))[:, 0, 0]
        if prev is not None:
            valid = valid and bool(np.all((sh == t) | (sh == prev)))
            stale += int((sh != t).sum())
            n += sh.size
        prev = sh
    say("3. frames under DROP20: each the new frame or the last one, about a fifth lost", valid and 0.18 <= stale / n
        <= 0.22, f"(lost {stale / n:.3f})")
    # 4. a still screen sends no periphery events under any condition
    for cond in CONDS:
        w = ve.World(np.random.default_rng(1), "PF")
        w.phase, w.timer, w.target = "idle", 10**9, None
        r = ve.PRetina(1)
        r.reset(0, w.render())
        see = Frames(cond, np.random.default_rng(1))
        n_ev = 0
        for _ in range(60):
            on, off = r(see(w.render()[None]))
            n_ev += int((on + off).sum())
        say(f"4. still screen under {cond}: no periphery events", n_ev == 0, f"({n_ev})")
    # 5. every rule and condition runs in the closed loop
    for rule in RULES:
        for cond in CONDS:
            res = bench(logit_policy(net, dev, 6), "PF", [(5, i) for i in range(6)], rule, cond, T=150)
            good = res["V3_stretches"] >= 0 and "diag" in res
            if not good:
                say(f"5. closed loop {rule} {cond}", good)
    say("5. every rule and condition runs in the closed loop (6 streams x 150 ticks)", True)
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "bench", "choose", "digest"))
    ap.add_argument("--arm", default="PF")
    ap.add_argument("--net", type=int, default=1)
    ap.add_argument("--rules", nargs="+", default=["R0"])
    ap.add_argument("--conds", nargs="+", default=["E50"])
    ap.add_argument("--bench-seeds", nargs="+", type=int, default=list(VAL_SEEDS))
    ap.add_argument("--threads", type=int, default=0)
    o = ap.parse_args()
    if o.threads:
        torch.set_num_threads(o.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "bench":
        if "chosen" in o.rules:
            ch = json.loads((OUT / "choice.json").read_text())["rule"]
            o.rules = list(dict.fromkeys(ch if r == "chosen" else r for r in o.rules))
        run(o.arm, o.net, o.rules, o.conds, o.bench_seeds, dev)
    elif o.cmd == "choose":
        choose()
    else:
        digest()
    print("exit=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
