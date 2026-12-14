"""CJ1b, a measurement made after its marks were judged (15 December 2026): on which ticks does the planner's answer
differ from the oracle's, and does the hand read the difference? Registered in pass_marks_cj1b_slow_planner.txt,
NOTE 2, before this script existed. It changes no mark.

It runs draw_wish.py's own test for LF + LB, seeds 1-3, with CS3's planners and with the slow-practised ones, and
watches two of its calls from outside: the oracle's answer, and the lanes the glue builds for the hand. Each tick with
a wish on is counted by the world's phase (approach: on the way to the start; trace: from the first press), by the
pen, and by the two answers. Nothing in draw_wish.py is changed, so the test's own summary must come out as in its
digest. No training. Processors only.

usage (from lane_bench/):
  python -I -B -u draw_wish_agree.py check
  python -I -B -u draw_wish_agree.py run --seed 1 [--slow]
  python -I -B -u draw_wish_agree.py all
  python -I -B -u draw_wish_agree.py digest
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_plan as cp  # noqa: E402
import draw_wish as dw  # noqa: E402

OUT = dw.OUT
SEEDS = dw.SEEDS
NAMES = ("IDLE", "way 0", "way 1", "way 2", "way 3", "DONE")
KINDS = ("same answer", "other answer, same lanes", "other answer, other lanes")


def reads(w, a):
    """What CH2's lanes take from the planner's answer on this tick: draw_wish.Glue.hand_lanes, branch by branch."""
    heading = 1 <= a <= 4
    if w.phase == "approach":
        return ("the press point at the start",)
    if heading and not w.pen:
        return ("the press point where the pen was last down",)
    if w.pen and heading:
        return ("this way", a)
    if w.pen and a == cp.DONE:
        return ("the end",)
    return ("nothing",)


def watch(planner, hand, p_net=None, h_net=None, **kw):
    """draw_wish.bench, unchanged, with every tick that has a wish on counted. Returns the bench's own summary, the
    counts by (phase, pen, kind) and the differing answers by (phase, oracle's, planner's)."""
    counts, pairs, box = collections.Counter(), collections.Counter(), {}
    o_step, g_lanes = dw.Oracle.step, dw.Glue.hand_lanes

    def step(self, wish, done):
        out = o_step(self, wish, done)
        if "truth" not in box:                               # the bench steps the true oracle first on every tick
            box["truth"] = out
        return out

    def lanes(self, worlds, ans):
        truth = box.pop("truth")
        for b, w in enumerate(worlds):
            if dw.wish_on(w) < 0:
                continue
            t, a = int(truth[b]), int(ans[b])
            kind = KINDS[0] if t == a else KINDS[1] if reads(w, t) == reads(w, a) else KINDS[2]
            counts[(w.phase, "pen down" if w.pen else "pen up", kind)] += 1
            if t != a:
                pairs[(w.phase, NAMES[t], NAMES[a])] += 1
        return g_lanes(self, worlds, ans)

    dw.Oracle.step, dw.Glue.hand_lanes = step, lanes
    try:
        res = dw.bench(planner, hand, p_net, h_net, **kw)
    finally:
        dw.Oracle.step, dw.Glue.hand_lanes = o_step, g_lanes
    return res, counts, pairs


def name(seed, slow):
    return OUT / f"agree_LF_LB_s{seed}{dw.tag(slow)}.json"


def run(seed, slow):
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    res, counts, pairs = watch("LF", "LB", dw.load_planner("LF", seed, slow), dw.load_hand("LB", seed))
    out = dict(seed=seed, slow=slow, wishes=res["wishes"], right_pct=res["right_pct"],
               planner_agrees_pct=res["planner_agrees_pct"], by_wish={k: v["right_pct"] for k, v in res["by_wish"].items()},
               counts=[list(k) + [n] for k, n in sorted(counts.items())],
               pairs=[list(k) + [n] for k, n in pairs.most_common(12)], seconds=round(time.perf_counter() - t0, 1))
    name(seed, slow).write_text(json.dumps(out, indent=1))
    print(f"[agree s{seed}{dw.tag(slow)}] right {out['right_pct']}% agrees {out['planner_agrees_pct']}% "
          f"{dict((' / '.join(k), n) for k, n in sorted(counts.items()))}", flush=True)


def run_all():
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", KMP_BLOCKTIME="0")
    live = []
    for slow in (False, True):
        for s in SEEDS:
            cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "draw_wish_agree.py"), "run", "--seed", str(s)]
            live.append(subprocess.Popen(cmd + (["--slow"] if slow else []), env=env, cwd=str(HERE)))
    bad = sum(p.wait() != 0 for p in live)
    print(f"{time.strftime('%H:%M:%S')} all ended; {bad} with a non-zero return code", flush=True)


def digest():
    lines = ["CJ1b, measured after its marks were judged (draw_wish_agree.py; pass_marks_cj1b_slow_planner.txt, NOTE 2): on "
             "which ticks does the planner's answer differ from the oracle's?",
             "Pair LF + LB in draw_wish.py's own test (200 streams of 1,500 ticks, bench seed 7). Ticks with a wish on. "
             "'approach': on the way to the start; 'trace': from the first press.",
             "'same lanes': the answers differ and the hand's lanes do not read the difference (Glue.hand_lanes); 'other "
             "lanes': they do. 'right' and 'agrees' are the test's own figures and must equal the digest's.",
             "",
             "practice seed wishes  right agrees |    ticks      same | other answer: approach, same lanes | trace, same "
             "lanes | trace, other lanes: pen down |   pen up | pen-up ticks of these a wish"]
    rows = {}
    for slow in (False, True):
        for s in SEEDS:
            if not name(s, slow).exists():
                continue
            r = json.loads(name(s, slow).read_text())
            c = collections.Counter()
            for phase, pen, kind, n in r["counts"]:
                c[(phase, kind)] += n
                c[(phase, kind, pen)] += n
            tot = sum(n for k, n in c.items() if len(k) == 2)
            same = c[("approach", KINDS[0])] + c[("trace", KINDS[0])]
            assert c[("approach", KINDS[2])] == 0
            rows[(s, slow)] = (r, c, tot, same)
            lines.append(f"{'slow' if slow else 'CS3':8s} {s:4d} {r['wishes']:6d} {r['right_pct']:6.2f} "
                         f"{r['planner_agrees_pct']:6.2f} | {tot:8,d} {same:9,d} | {c[('approach', KINDS[1])]:34,d} | "
                         f"{c[('trace', KINDS[1])]:17,d} | {c[('trace', KINDS[2], 'pen down')]:28,d} | "
                         f"{c[('trace', KINDS[2], 'pen up')]:8,d} | {c[('trace', KINDS[2], 'pen up')] / max(1, r['wishes']):28.3f}")
    lines += ["", "The commonest differing answers (phase: the oracle's answer -> the planner's, ticks)"]
    for (s, slow), (r, c, tot, same) in rows.items():
        top = "; ".join(f"{p}: {t} -> {a}, {n:,}" for p, t, a, n in r["pairs"][:5])
        lines.append(f"  {'slow' if slow else 'CS3':4s} s{s}: {top if top else 'none'}")
    lines += ["", "CHECKS"]
    for (s, slow), (r, c, tot, same) in rows.items():
        lines.append(f"  {'slow' if slow else 'CS3':4s} s{s}: same answers {100.0 * same / max(1, tot):.2f}% of ticks; the test's "
                     f"own 'agrees' {r['planner_agrees_pct']:.2f}%")
    sl = [rows[k] for k in rows if k[1]]
    if len(sl) == len(SEEDS):
        other = sum(c[("trace", KINDS[2])] for _, c, _, _ in sl)
        diff = sum(tot - same for _, _, tot, same in sl)
        appr = sum(c[("approach", KINDS[1])] for _, c, _, _ in sl)
        lines += ["", f"PREDICTION (85%): with the slow-practised planners every differing tick leaves the hand's lanes the "
                      f"same, and at least nine in ten are in the approach. Differing ticks {diff:,}; of them in the approach "
                      f"{appr:,} ({100.0 * appr / max(1, diff):.2f}%); changing the lanes {other:,}: "
                      f"{'HELD' if other == 0 and appr >= 0.9 * diff else 'DID NOT HOLD'}",
                  f"Of those {other:,} ticks, with the pen down {sum(c[('trace', KINDS[2], 'pen down')] for _, c, _, _ in sl):,}"
                  f" and with the pen up {sum(c[('trace', KINDS[2], 'pen up')] for _, c, _, _ in sl):,}. With the pen up "
                  f"and a way answered the glue shows a press point where the pen was last down; with DONE it shows nothing."]
    text = "\n".join(lines) + "\n"
    (OUT / "agree_by_phase.txt").write_text(text)
    print(text)


def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    plain = dw.bench("O", "C", B=8, T=500, seed=11)
    res, counts, pairs = watch("O", "C", B=8, T=500, seed=11)
    tot = sum(counts.values())
    say("1. watching changes nothing: the oracle pair's summary is the same with and without it, every tick with a wish "
        "on is counted and every answer is the same", res == plain and tot > 0 and not pairs
        and all(k[2] == KINDS[0] for k in counts) and dw.Oracle.step.__qualname__ == "Oracle.step"
        and dw.Glue.hand_lanes.__qualname__ == "Glue.hand_lanes", f"{tot:,} ticks, {res['wishes']} wishes")
    res, counts, pairs = watch("O", "C", B=8, T=500, seed=11, flip=True)
    tot = sum(counts.values())
    same = sum(n for k, n in counts.items() if k[2] == KINDS[0])
    appr_diff = sum(n for k, n in counts.items() if k[0] == "approach" and k[2] != KINDS[0])
    trace_other = sum(n for k, n in counts.items() if k[0] == "trace" and k[2] == KINDS[2])
    say("2. a planner with every turn mirrored answers as the oracle does until the first turn, so nothing differs in "
        "the approach; its differing answers in the trace change the lanes; the share of same answers is the test's "
        "own 'agrees'", appr_diff == 0 and trace_other > 0 and abs(100.0 * same / tot - res["planner_agrees_pct"]) < 0.006,
        f"trace {trace_other:,} ticks with other lanes; agrees {res['planner_agrees_pct']}%")

    class W:                                                 # a stand-in world: only what reads() looks at
        def __init__(self, phase, pen):
            self.phase, self.pen = phase, pen

    appr, down, up = W("approach", False), W("trace", True), W("trace", False)
    say("3. the lanes' rule: in the approach no answer is read; with the pen down in the trace two ways differ, a way "
        "and DONE differ, and IDLE gives nothing; with the pen up every way gives the same press point and DONE gives "
        "nothing", len({reads(appr, a) for a in range(6)}) == 1 and reads(down, 1) != reads(down, 2)
        and reads(down, 1) != reads(down, cp.DONE) and reads(down, cp.IDLE) == ("nothing",)
        and len({reads(up, a) for a in (1, 2, 3, 4)}) == 1 and reads(up, cp.DONE) == ("nothing",)
        and reads(up, 1) != reads(up, cp.DONE))
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "all", "digest"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--slow", action="store_true")
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        run(a.seed, a.slow)
    elif a.cmd == "all":
        run_all()
        digest()
    else:
        digest()


if __name__ == "__main__":
    main()
