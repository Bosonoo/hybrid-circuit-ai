#!/usr/bin/env python3
"""Crowd probe 2: is it the notebook or the carried state? (eval only)

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_crowd_probe2.txt.

  python -I -B -u crowd_probe2.py check
  python -I -B -u crowd_probe2.py run --arm H|Hdt|L2dtU --seed 1
  python -I -B -u crowd_probe2.py digest

The crowd probe (crowd_probe.py) found that naming falls over the first 12-16 turns of a long conversation even when
every question is different. A network carries two things from turn to turn: its notebook (the last 256 notes, one per
heard character, read by the recall and copy paths) and its state (H's hidden numbers; the circuit's voltages). This
probe runs crowd_probe.py's "60 different questions" conversation again, with the same questions, takes and random
draws, in three ways. Before each new turn (after the answer, before the pause and the next question):
  none         nothing is changed (crowd_probe.py's conversation, run again);
  clear_notes  every note is forgotten (the notebook is emptied; the state is kept);
  reset_state  the state goes back to rest (H's hidden numbers, the circuit's voltages; the notebook is kept).
Results go to results/crowd_probe2/.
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
import crowd_probe as cp  # noqa: E402

OUT = HERE / "results" / "crowd_probe2"
MODES = ("none", "clear_notes", "reset_state")
NOTEBOOK = ("keys", "vals", "valid", "nxt", "pos")


def intervene(st, net, mode):
    """Change the stepper's state before a new turn."""
    if mode == "clear_notes":
        st.st = dict(st.st, valid=torch.zeros_like(st.st["valid"]), nxt=torch.full_like(st.st["nxt"], -1))
    elif mode == "reset_state":
        B, ring = st.st["valid"].shape
        rest = net.start(B, ring)
        st.st = {k: (st.st[k] if k in NOTEBOOK else rest[k].to(st.st[k].dtype)) for k in st.st}


@torch.no_grad()
def session(net, vocab, dev, seed, plan, mode, rnd=cp.ROUND):
    """crowd_probe.session with the intervention before each new turn."""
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
            intervene(st, net, mode)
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


def run(arm, seed, dev):
    t0 = time.perf_counter()
    net, vocab = cp.load(arm, seed, dev)
    T = cp.new_pairings()
    unique, _ = cp.plans(T, seed)
    res = dict(arm=arm, seed=seed, takes=cp.TAKES, turns=cp.TURNS)
    for mode in MODES:
        res[mode] = session(net, vocab, dev, seed, unique, mode)
        print(f"[{arm} s{seed}] {mode:11s} rounds {res[mode]['rounds']} loops {res[mode]['loops_pct']}%", flush=True)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def digest():
    fmt = lambda xs: " ".join(f"{v:5.1f}" for v in xs)  # noqa: E731
    lines = ["CROWD PROBE 2: THE NOTEBOOK OR THE CARRIED STATE? (crowd_probe2.py; pass_marks_crowd_probe2.txt). Eval only.",
             "Naming the subject, % of answers, by round of 12 turns; 60 different questions, 16 takes, 1 s between turns.",
             "arm    seed | from rest | nothing changed               | notes forgotten each turn     | state reset each turn"]
    verdict = {}
    for arm in cp.ARMS:
        for seed in (1, 2, 3):
            p = OUT / f"{arm}_s{seed}.json"
            if not p.exists():
                lines.append(f"{arm:6s} {seed}    | missing")
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            q = cp.OUT / f"{arm}_s{seed}.json"
            rest = json.loads(q.read_text(encoding="utf-8"))["from_rest_pct"] if q.exists() else float("nan")
            n, c, s = (r[m]["rounds"] for m in MODES)
            lines.append(f"{arm:6s} {seed}    |   {rest:5.1f}   | {fmt(n)} | {fmt(c)} | {fmt(s)}")
            holds = lambda xs: float(np.mean(xs[1:])) >= xs[0] - 10.0  # noqa: E731
            verdict.setdefault(arm, []).append((holds(c), holds(s), float(np.mean(c[1:])) - float(np.mean(n[1:])),
                                                float(np.mean(s[1:])) - float(np.mean(n[1:]))))
    lines.append("")
    lines.append("Q1: notes forgotten, rounds 2-5 within 10 points of round 1.  Q2: state reset, the same.  "
                 "Gain: rounds 2-5 against nothing changed.")
    for arm, v in verdict.items():
        lines.append(f"{arm:6s}: Q1 {['yes' if a else 'no' for a, _, _, _ in v]}  Q2 {['yes' if b else 'no' for _, b, _, _ in v]}"
                     f"  gain notes {[round(g, 1) for _, _, g, _ in v]}  gain state {[round(g, 1) for _, _, _, g in v]}")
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

    T = cp.new_pairings()
    unique, _ = cp.plans(T, 1)
    for arm in cp.ARMS:
        net, vocab = cp.load(arm, 1, dev)
        st = rm.Stepper(net, 2, dev, an.ANSWER_TEMP)
        rm.feed_question(st, vocab, [unique[0][0]["q"], unique[1][0]["q"]], dev, 0)
        rm.say(st, vocab, dev, torch.Generator(device=dev).manual_seed(1))
        before = {k: v.clone() for k, v in st.st.items()}
        had_notes = int(before["valid"].sum())
        intervene(st, net, "clear_notes")
        ok1 = int(st.st["valid"].sum()) == 0 and all(torch.equal(before[k], st.st[k]) for k in before
                                                       if k not in ("valid", "nxt"))
        st.st = {k: v.clone() for k, v in before.items()}
        intervene(st, net, "reset_state")
        rest = net.start(2)
        ok2 = all(torch.equal(before[k], st.st[k]) for k in before if k in NOTEBOOK) and all(
            torch.equal(rest[k].to(st.st[k].dtype), st.st[k]) for k in before if k not in NOTEBOOK)
        moved = [k for k in before if k not in NOTEBOOK and not torch.equal(before[k], rest[k].to(before[k].dtype))]
        ck(had_notes > 0 and ok1 and ok2 and moved,
           f"{arm}: forgetting empties {had_notes} notes and keeps the state; resetting returns {moved} to rest and "
           f"keeps the notebook")
        small = session(net, vocab, dev, 1, [p[:4] for p in unique[:2]], "clear_notes", rnd=2)
        ck(len(small["rounds"]) == 2, f"{arm}: a 4-turn conversation runs with notes forgotten each turn")
    print(f"selftest {'PASS' if not fails else 'FAIL'}", flush=True)
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--arm", default="L2dtU", choices=cp.ARMS)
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
