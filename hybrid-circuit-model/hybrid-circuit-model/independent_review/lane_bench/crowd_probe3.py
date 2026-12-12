#!/usr/bin/env python3
"""Crowd probe 3: can the notebook simply forget at turn boundaries? (eval only)

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_crowd_probe3.txt.

  python -I -B -u crowd_probe3.py check
  python -I -B -u crowd_probe3.py run --arm H|Hdt|L2dtU --seed 1
  python -I -B -u crowd_probe3.py digest

Crowd probe 2 found that old notes cause the fall in long conversations: with the notebook emptied before every turn,
naming stays at the from-rest level for 60 turns (H, H-dt and L2-dtU alike), while resetting the state does not
help. But a follow-up ("Where does it live?") may need the turn before. This probe measures, before each new turn:
  none            nothing is changed;
  clear_notes     every note is forgotten (crowd probe 2's change);
  keep_last_turn  notes older than the previous turn are forgotten (the previous turn's question and answer stay).
For each: T1 (remember.py's follow-up test on new pairings: the turn before asks the same subject's other question,
or, as the control, another subject's), and, for keep_last_turn, crowd_probe.py's 60-turn conversation with 60
different questions. Results go to results/crowd_probe3/.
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
import turns as tn  # noqa: E402
import crowd_probe as cp  # noqa: E402
import crowd_probe2 as cp2  # noqa: E402

OUT = HERE / "results" / "crowd_probe3"
MODES = ("none", "clear_notes", "keep_last_turn")


def forget(st, net, mode, turn_start):
    """Before a new turn. turn_start: notes written before the previous turn began. Returns the new turn's start."""
    if mode == "clear_notes":
        cp2.intervene(st, net, "clear_notes")
    elif mode == "keep_last_turn":
        pos = st.st["pos"]
        ring = st.st["valid"].shape[1]
        slots = torch.arange(ring, device=pos.device)[None, :]
        held = pos[:, None] - 1 - ((pos[:, None] - 1 - slots) % ring)      # the note number each slot holds
        st.st = dict(st.st, valid=st.st["valid"] & (held >= turn_start[:, None]))
    return st.st["pos"].clone()


@torch.no_grad()
def followups(net, vocab, dev, seed, mode):
    """layered.eval_stage's T1 on new pairings, with the change made before the follow-up turn."""
    rm.set_data("converse")
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    rm.set_data("turns12")
    Tf = [q for q in tests if q["set"] == "new pairing" and q.get("cat") in tn.FOLLOW]
    fq = [tn.FOLLOW[q["cat"]][q["pattern"]] for q in Tf]
    gen = torch.Generator(device=dev).manual_seed(9500 + seed)
    got = {}
    for cond, first in (("about it", [q["other_pattern_q"] for q in Tf]),
                        ("about another", [q["other_subject_q"] for q in Tf])):
        st = rm.Stepper(net, len(Tf), dev)
        rm.feed_question(st, vocab, first, dev, 0)
        rm.say(st, vocab, dev, gen)
        forget(st, net, mode, torch.zeros_like(st.st["pos"]))
        rm.next_turn(st, vocab, fq, dev, 50)
        got[cond] = [a for a, _ in rm.say(st, vocab, dev, gen)]
    return dict(n=len(Tf), named_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got["about it"], Tf)]),
                control_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got["about another"], Tf)]),
                examples=[dict(first=q["other_pattern_q"], follow=f, said=a)
                          for q, f, a in list(zip(Tf, fq, got["about it"]))[:4]])


@torch.no_grad()
def session(net, vocab, dev, seed, plan, mode, rnd=cp.ROUND):
    """crowd_probe.session with the change before each new turn."""
    turns = len(plan[0])
    gen = torch.Generator(device=dev).manual_seed(8700 + seed)
    st = rm.Stepper(net, len(plan), dev, an.ANSWER_TEMP)
    named = np.zeros((len(plan), turns), dtype=bool)
    loops = np.zeros((len(plan), turns), dtype=bool)
    start = torch.zeros(len(plan), dtype=torch.long, device=st.st["pos"].device)
    for j in range(turns):
        qs = [p[j]["q"] for p in plan]
        if j == 0:
            rm.feed_question(st, vocab, qs, dev, 0)
        else:
            start = forget(st, net, mode, start)
            rm.next_turn(st, vocab, qs, dev, pause=50)
        said = rm.say(st, vocab, dev, gen)
        for b, (a, _) in enumerate(said):
            named[b, j] = an.mentions(a, plan[b][j]["words"])
            loops[b, j] = rm.loops(a)
    return dict(rounds=[round(100.0 * float(named[:, r * rnd:(r + 1) * rnd].mean()), 2) for r in range(turns // rnd)],
                per_turn=[round(100.0 * float(named[:, j].mean()), 2) for j in range(turns)],
                loops_pct=round(100.0 * float(loops.mean()), 2))


def run(arm, seed, dev):
    t0 = time.perf_counter()
    net, vocab = cp.load(arm, seed, dev)
    res = dict(arm=arm, seed=seed)
    for mode in MODES:
        res[f"T1_{mode}"] = followups(net, vocab, dev, seed, mode)
        print(f"[{arm} s{seed}] T1 {mode:14s} named {res[f'T1_{mode}']['named_pct']}% "
              f"(control {res[f'T1_{mode}']['control_pct']}%)", flush=True)
    T = cp.new_pairings()
    unique, _ = cp.plans(T, seed)
    res["session_keep_last_turn"] = session(net, vocab, dev, seed, unique, "keep_last_turn")
    print(f"[{arm} s{seed}] 60 turns, keep_last_turn: rounds {res['session_keep_last_turn']['rounds']}", flush=True)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def digest():
    fmt = lambda xs: " ".join(f"{v:5.1f}" for v in xs)  # noqa: E731
    lines = ["CROWD PROBE 3: CAN THE NOTEBOOK FORGET AT TURN BOUNDARIES? (crowd_probe3.py; pass_marks_crowd_probe3.txt)",
             "T1: naming the subject in a follow-up / its control (%). 60 turns: naming by round of 12 (60 different "
             "questions; none and clear_notes from crowd probe 2).",
             "arm    seed | T1 none     T1 clear    T1 keep-last | 60 turns none                 | clear_notes                   "
             "| keep_last_turn"]
    verdict = {}
    for arm in cp.ARMS:
        for seed in (1, 2, 3):
            p = OUT / f"{arm}_s{seed}.json"
            if not p.exists():
                lines.append(f"{arm:6s} {seed}    | missing")
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            q = cp2.OUT / f"{arm}_s{seed}.json"
            r2 = json.loads(q.read_text(encoding="utf-8")) if q.exists() else None
            t = [r[f"T1_{m}"] for m in MODES]
            k = r["session_keep_last_turn"]["rounds"]
            n = r2["none"]["rounds"] if r2 else None
            c = r2["clear_notes"]["rounds"] if r2 else None
            lines.append(f"{arm:6s} {seed}    | " + "  ".join(f"{x['named_pct']:4.1f}/{x['control_pct']:4.1f}" for x in t)
                         + f"  | {fmt(n) if n else '(none)'} | {fmt(c) if c else '(none)'} | {fmt(k)}")
            r1 = t[2]["named_pct"] >= 50.0 and t[2]["named_pct"] >= 3 * t[2]["control_pct"]
            r2_ = float(np.mean(k[1:])) >= k[0] - 10.0
            r3 = t[1]["named_pct"] >= 50.0 and t[1]["named_pct"] >= 3 * t[1]["control_pct"]
            verdict.setdefault(arm, []).append((r1, r2_, r3))
    lines.append("")
    lines.append("R1: keep_last_turn passes T1 (>= 50% and >= 3x control).  R2: keep_last_turn, 60-turn rounds 2-5 within "
                 "10 points of round 1.  R3: clear_notes passes T1.")
    for arm, v in verdict.items():
        lines.append(f"{arm:6s}: R1 {['yes' if a else 'no' for a, _, _ in v]}  R2 {['yes' if b else 'no' for _, b, _ in v]}"
                     f"  R3 {['yes' if c else 'no' for _, _, c in v]}")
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
        gen = torch.Generator(device=dev).manual_seed(1)
        st = rm.Stepper(net, 2, dev, an.ANSWER_TEMP)
        start = torch.zeros(2, dtype=torch.long, device=st.st["pos"].device)
        notes_per_turn, prev = [], start
        for j in range(4):                                       # four turns, keeping only the turn before
            qs = [unique[0][j]["q"], unique[1][j]["q"]]
            if j == 0:
                rm.feed_question(st, vocab, qs, dev, 0)
            else:
                prev = start
                start = forget(st, net, "keep_last_turn", start)
                rm.next_turn(st, vocab, qs, dev, pause=50)
            rm.say(st, vocab, dev, gen)
            notes_per_turn.append(int(st.st["valid"][0].sum()))
        # after turn 4 the valid notes are exactly those written since turn 3 began (turns 3 and 4)
        ring = st.st["valid"].shape[1]
        pos = st.st["pos"][0]
        slots = torch.arange(ring, device=pos.device)
        held = pos - 1 - ((pos - 1 - slots) % ring)
        want = (held >= prev[0]) & (held >= 0)
        ok = bool(torch.equal(st.st["valid"][0], want)) and notes_per_turn[-1] < int(pos)
        ck(ok, f"{arm}: keep_last_turn keeps exactly the notes since the turn before began ({notes_per_turn} valid "
               f"after turns 1-4; {int(pos)} written)")
        t1 = followups(net, vocab, dev, 1, "keep_last_turn")
        ck(t1["n"] > 50 and 0.0 <= t1["named_pct"] <= 100.0, f"{arm}: T1 runs with keep_last_turn "
                                                             f"(named {t1['named_pct']}%, control {t1['control_pct']}%)")
    # the slot arithmetic: with 300 notes written in a 256-slot ring, slot s holds note 256 + s for s < 44
    pos = torch.tensor([300])
    slots = torch.arange(256)[None, :]
    held = pos[:, None] - 1 - ((pos[:, None] - 1 - slots) % 256)
    ck(int(held[0, 0]) == 256 and int(held[0, 43]) == 299 and int(held[0, 44]) == 44 and int(held[0, 255]) == 255,
       "slot arithmetic: in a 256-slot ring after 300 notes, slot 0 holds note 256, slot 43 note 299, slot 44 note 44")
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
