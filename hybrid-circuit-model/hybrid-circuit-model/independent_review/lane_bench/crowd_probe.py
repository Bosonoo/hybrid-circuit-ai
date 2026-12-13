#!/usr/bin/env python3
"""Crowd probe: why does naming fall after the first 12 turns of a long conversation? (eval only)

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_crowd_probe.txt.

  python -I -B -u crowd_probe.py check
  python -I -B -u crowd_probe.py run --arm H|Hdt|L2dtU --seed 1
  python -I -B -u crowd_probe.py digest

Y1's 60-turn session asks remember.py's 12 SESSION lines five times over. Every network names the subject far less
from turn 13 on, and practice with longer runs (L2-dtL) did not change that. Turn 13 is both "past 12 turns" and "the
first repeated question". This probe separates the two with two 60-turn conversations (16 takes each, 1 s between
turns, remember.py's own stepping and scoring), built from M2's new-pairing test questions:
  unique    60 different questions in each take (a different random draw for each take);
  repeat12  12 different questions, asked five times over in the same order (as Y1's session does with SESSION).
Plus naming from rest for all the new-pairing questions (M2's measure). Networks: turns12 H, turns12 H-dt (through
y1_hdt.HdtNet) and L2-dtU (l2_dtu.py's networks). Results go to results/crowd_probe/.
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
import answer as an  # noqa: E402
import remember as rm  # noqa: E402
import y1_hdt as y1  # noqa: E402
import l2_dt as l2  # noqa: E402

OUT = HERE / "results" / "crowd_probe"
ARMS = ("H", "Hdt", "L2dtU")
TAKES, TURNS, ROUND = 16, 60, 12


def load(arm, seed, dev):
    y1.setup()
    if arm == "L2dtU":
        l2.TAG = "dtu_"
        return l2.load_dt(seed, dev)
    net, vocab, _ = rm.load(arm, seed, dev)
    net.eval()
    return net, vocab


def new_pairings():
    rm.set_data("converse")
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    rm.set_data("turns12")
    return [q for q in tests if q["set"] == "new pairing"]


def plans(T, seed, takes=TAKES, turns=TURNS, rnd=ROUND):
    rng = np.random.default_rng(4100 + seed)
    unique = [[T[i] for i in rng.choice(len(T), turns, replace=False)] for _ in range(takes)]
    repeat = []
    for _ in range(takes):
        first = [T[i] for i in rng.choice(len(T), rnd, replace=False)]
        repeat.append(first * (turns // rnd))
    return unique, repeat


@torch.no_grad()
def session(net, vocab, dev, seed, plan, rnd=ROUND):
    """One unbroken conversation per take (plan: one list of test records per take), 1 s between turns."""
    turns = len(plan[0])
    gen = torch.Generator(device=dev).manual_seed(8700 + seed)
    st = rm.Stepper(net, len(plan), dev, an.ANSWER_TEMP)
    named = np.zeros((len(plan), turns), dtype=bool)
    loops = np.zeros((len(plan), turns), dtype=bool)
    examples = []
    for j in range(turns):
        qs = [p[j]["q"] for p in plan]
        if j == 0:
            rm.feed_question(st, vocab, qs, dev, 0)
        else:
            rm.next_turn(st, vocab, qs, dev, pause=50)
        said = rm.say(st, vocab, dev, gen)
        for b, (a, _) in enumerate(said):
            named[b, j] = an.mentions(a, plan[b][j]["words"])
            loops[b, j] = rm.loops(a)
        if j % rnd in (0, rnd - 1):
            examples.append(dict(turn=j + 1, q=qs[0], said=said[0][0]))
    return dict(rounds=[round(100.0 * float(named[:, r * rnd:(r + 1) * rnd].mean()), 2) for r in range(turns // rnd)],
                per_turn=[round(100.0 * float(named[:, j].mean()), 2) for j in range(turns)],
                loops_pct=round(100.0 * float(loops.mean()), 2), examples=examples)


@torch.no_grad()
def from_rest(net, vocab, dev, seed, T):
    gen = torch.Generator(device=dev).manual_seed(9100 + seed)
    got = rm.generate(lambda B: rm.Stepper(net, B, dev), vocab, [q["q"] for q in T], dev, gen)
    return round(100.0 * float(np.mean([an.mentions(a, q["words"]) for a, q in zip(got, T)])), 2)


def run(arm, seed, dev):
    t0 = time.perf_counter()
    net, vocab = load(arm, seed, dev)
    T = new_pairings()
    unique, repeat = plans(T, seed)
    res = dict(arm=arm, seed=seed, takes=TAKES, turns=TURNS, questions=len(T))
    res["from_rest_pct"] = from_rest(net, vocab, dev, seed, T)
    res["unique"] = session(net, vocab, dev, seed, unique)
    res["repeat12"] = session(net, vocab, dev, seed, repeat)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    print(f"[{arm} s{seed}] from rest {res['from_rest_pct']}% | unique rounds {res['unique']['rounds']} | "
          f"repeat12 rounds {res['repeat12']['rounds']} ({res['seconds']} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def session_rounds(arm, seed):
    """Y1's 60-turn session (SESSION five times) for the same network, from the runs that measured it."""
    if arm == "L2dtU":
        p = HERE / "results" / "l2_dtu" / f"timing_L2dtU_s{seed}.json"
    else:
        p = HERE / "results" / "y1_hdt" / "extra" / f"{arm}_s{seed}.json"
    if not p.exists():
        return None
    return [r["names_subject_pct"] for r in json.loads(p.read_text(encoding="utf-8"))["session60_plain256"]]


def digest():
    fmt = lambda xs: " ".join(f"{v:5.1f}" for v in xs) if xs else "  (none)"  # noqa: E731
    lines = ["CROWD PROBE: WHY NAMING FALLS AFTER 12 TURNS (crowd_probe.py; pass_marks_crowd_probe.txt). Eval only.",
             "Naming the subject, % of answers, by round of 12 turns (16 takes, 1 s between turns).",
             "arm    seed | from rest | 60 different questions        | 12 questions x 5              | Y1's SESSION x 5"]
    verdict = {}
    for arm in ARMS:
        for seed in (1, 2, 3):
            p = OUT / f"{arm}_s{seed}.json"
            if not p.exists():
                lines.append(f"{arm:6s} {seed}    | missing")
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            u, k = r["unique"]["rounds"], r["repeat12"]["rounds"]
            lines.append(f"{arm:6s} {seed}    |   {r['from_rest_pct']:5.1f}   | {fmt(u)} | {fmt(k)} | "
                         f"{fmt(session_rounds(arm, seed))}")
            p1 = float(np.mean(u[1:])) >= u[0] - 10.0
            p2 = float(np.mean(k[1:])) <= k[0] - 15.0
            verdict.setdefault(arm, []).append((p1, p2))
    lines.append("")
    lines.append("P1: with 60 different questions, rounds 2-5 within 10 points of round 1.  "
                 "P2: with 12 questions asked again, rounds 2-5 more than 15 points below round 1.")
    for arm, v in verdict.items():
        lines.append(f"{arm:6s}: P1 {['yes' if a else 'no' for a, _ in v]}  P2 {['yes' if b else 'no' for _, b in v]}")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text, end="")


def check(dev):
    fails = []

    def ck(ok, msg):
        print(f"selftest {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(msg)

    T = new_pairings()
    ck(len(T) > TURNS and all(q.get("words") for q in T), f"{len(T)} new-pairing questions, each with its subject words")
    unique, repeat = plans(T, 1)
    ck(all(len({q["q"] for q in p}) == TURNS for p in unique), "unique: 60 different questions in every take")
    ck(all(len({q["q"] for q in p}) == ROUND and len(p) == TURNS and p[:ROUND] == p[ROUND:2 * ROUND] for p in repeat),
       "repeat12: 12 different questions, asked five times in the same order")
    ck(len({unique[0][0]["q"], unique[1][0]["q"], unique[2][0]["q"]}) > 1, "the takes draw different questions")
    for arm in ARMS:
        net, vocab = load(arm, 1, dev)
        kind = type(net).__name__
        want = {"L2dtU": isinstance(net, l2.LayeredDtNet), "Hdt": isinstance(net, y1.HdtNet),
                "H": not isinstance(net, (l2.LayeredDtNet, y1.HdtNet))}[arm]
        small = session(net, vocab, dev, 1, [p[:4] for p in unique[:2]], rnd=2)
        ck(want and len(small["rounds"]) == 2 and len(small["per_turn"]) == 4,
           f"{arm} seed 1 loads as {kind} and holds a 4-turn conversation (e.g. {small['examples'][0]['said']!r})")
    ck(l2.TAG == "dtu_", "L2-dtU is read from layered_turns12_dtu_L2_s<seed>.pt")
    print(f"selftest {'PASS' if not fails else 'FAIL'}", flush=True)
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--arm", default="L2dtU", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.cmd == "check":
        sys.exit(0 if check(dev) else 1)
    if a.cmd == "run":
        run(a.arm, a.seed, dev)
    else:
        digest()
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
