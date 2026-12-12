#!/usr/bin/env python3
"""Crowd probe 4: a shorter notebook, with no turn boundaries (eval only).

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_crowd_probe4.txt.

  python -I -B -u crowd_probe4.py check --arm H|Hdt|L2dtU
  python -I -B -u crowd_probe4.py run --arm H|Hdt|L2dtU --seed 1
  python -I -B -u crowd_probe4.py digest

Crowd probe 3 found that forgetting at turn boundaries works in part: with only the previous turn's notes kept,
follow-ups keep working and part of the fall in long conversations goes. But that needs to know where each turn
begins, and the owner wants one continuous stream. Here the notebook simply holds fewer notes: a ring of W slots in
place of remember.py's 256, so at every character only the last W heard characters are kept (a turn writes about
100-150 notes). The same networks; nothing is retrained and nothing is forgotten at turns. For W = 32, 64 and 128:
T1 (the follow-up test) and crowd_probe.py's 60-turn conversation of 60 different questions (the same plan and random
draws as crowd probes 1-3). T1 also runs with W = 256 and must give crowd probe 3's numbers for "none" again.
Results go to results/crowd_probe4/.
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
import crowd_probe3 as cp3  # noqa: E402

OUT = HERE / "results" / "crowd_probe4"
WINDOWS = (32, 64, 128)


class WStepper(rm.Stepper):
    """remember.py's Stepper with a notebook of `ring` notes (remember.py's own has NOTES = 256)."""

    def __init__(self, net, B, dev, temp=an.ANSWER_TEMP, ring=rm.NOTES):
        self.net, self.temp = net, temp
        with torch.no_grad():
            self.P = net.physical()
            self.st = net.start(B, ring=ring)


@torch.no_grad()
def followups(net, vocab, dev, seed, ring):
    """crowd_probe3.followups with a notebook of `ring` notes and nothing forgotten at the turn."""
    rm.set_data("converse")
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    rm.set_data("turns12")
    Tf = [q for q in tests if q["set"] == "new pairing" and q.get("cat") in tn.FOLLOW]
    fq = [tn.FOLLOW[q["cat"]][q["pattern"]] for q in Tf]
    gen = torch.Generator(device=dev).manual_seed(9500 + seed)
    got = {}
    for cond, first in (("about it", [q["other_pattern_q"] for q in Tf]),
                        ("about another", [q["other_subject_q"] for q in Tf])):
        st = WStepper(net, len(Tf), dev, ring=ring)
        rm.feed_question(st, vocab, first, dev, 0)
        rm.say(st, vocab, dev, gen)
        rm.next_turn(st, vocab, fq, dev, 50)
        got[cond] = [a for a, _ in rm.say(st, vocab, dev, gen)]
    return dict(n=len(Tf), named_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got["about it"], Tf)]),
                control_pct=rm.pct([an.mentions(a, q["words"]) for a, q in zip(got["about another"], Tf)]),
                examples=[dict(first=q["other_pattern_q"], follow=f, said=a)
                          for q, f, a in list(zip(Tf, fq, got["about it"]))[:4]])


@torch.no_grad()
def session(net, vocab, dev, seed, plan, ring, rnd=cp.ROUND):
    """crowd_probe3.session with a notebook of `ring` notes and nothing forgotten at turns."""
    turns = len(plan[0])
    gen = torch.Generator(device=dev).manual_seed(8700 + seed)
    st = WStepper(net, len(plan), dev, an.ANSWER_TEMP, ring=ring)
    named = np.zeros((len(plan), turns), dtype=bool)
    loops = np.zeros((len(plan), turns), dtype=bool)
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
    return dict(rounds=[round(100.0 * float(named[:, r * rnd:(r + 1) * rnd].mean()), 2) for r in range(turns // rnd)],
                per_turn=[round(100.0 * float(named[:, j].mean()), 2) for j in range(turns)],
                loops_pct=round(100.0 * float(loops.mean()), 2))


def run(arm, seed, dev):
    t0 = time.perf_counter()
    net, vocab = cp.load(arm, seed, dev)
    res = dict(arm=arm, seed=seed, windows=list(WINDOWS))
    for ring in WINDOWS + (rm.NOTES,):
        res[f"T1_w{ring}"] = followups(net, vocab, dev, seed, ring)
        print(f"[{arm} s{seed}] T1 W={ring:3d} named {res[f'T1_w{ring}']['named_pct']}% "
              f"(control {res[f'T1_w{ring}']['control_pct']}%)", flush=True)
    T = cp.new_pairings()
    unique, _ = cp.plans(T, seed)
    for ring in WINDOWS:
        s = session(net, vocab, dev, seed, unique, ring)
        res[f"session_w{ring}"] = s
        print(f"[{arm} s{seed}] 60 turns, W={ring:3d}: rounds {s['rounds']} loops {s['loops_pct']}%", flush=True)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{arm}_s{seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def digest():
    m25 = lambda r: float(np.mean(r[1:]))  # noqa: E731   the mean of rounds 2-5
    nc = lambda t: f"{t['named_pct']:5.1f}/{t['control_pct']:4.1f}"  # noqa: E731
    t1_lines = ["T1: naming the subject in a follow-up / its control (%). W = 256 is the plain notebook; the last column is "
                "crowd probe 3's 'none', which it must repeat.",
                "arm    seed | W=32        W=64        W=128       W=256       | crowd probe 3"]
    s_lines = ["60 turns of different questions: naming in round 1 / mean of rounds 2-5 (%); for W, loops (%) in brackets. "
               "none and clear notes: crowd probe 2; keep last turn: crowd probe 3.",
               "arm    seed | none         clear notes  keep last turn | W=32                W=64                W=128"]
    verdict, repro = {}, []
    for arm in cp.ARMS:
        for seed in (1, 2, 3):
            p = OUT / f"{arm}_s{seed}.json"
            if not p.exists():
                t1_lines.append(f"{arm:6s} {seed}    | missing")
                s_lines.append(f"{arm:6s} {seed}    | missing")
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            r2 = json.loads((cp2.OUT / f"{arm}_s{seed}.json").read_text(encoding="utf-8"))
            r3 = json.loads((cp3.OUT / f"{arm}_s{seed}.json").read_text(encoding="utf-8"))
            ref = r3["T1_none"]
            t1_lines.append(f"{arm:6s} {seed}    | " + "  ".join(nc(r[f"T1_w{w}"]) for w in WINDOWS + (rm.NOTES,))
                            + f"  | {nc(ref)}")
            repro.append(abs(r[f"T1_w{rm.NOTES}"]["named_pct"] - ref["named_pct"])
                         + abs(r[f"T1_w{rm.NOTES}"]["control_pct"] - ref["control_pct"]))
            n, c, k = r2["none"]["rounds"], r2["clear_notes"]["rounds"], r3["session_keep_last_turn"]["rounds"]
            row = f"{arm:6s} {seed}    | {n[0]:5.1f}/{m25(n):5.1f}  {c[0]:5.1f}/{m25(c):5.1f}  {k[0]:5.1f}/{m25(k):5.1f}    |"
            for w in WINDOWS:
                s = r[f"session_w{w}"]
                row += f" {s['rounds'][0]:5.1f}/{m25(s['rounds']):5.1f} ({s['loops_pct']:4.1f})"
                t = r[f"T1_w{w}"]
                f1 = t["named_pct"] >= 50.0 and t["named_pct"] >= 3 * t["control_pct"]
                f2 = m25(s["rounds"]) >= m25(n) + 0.5 * (m25(c) - m25(n))
                f3 = m25(s["rounds"]) >= m25(k) - 3.0
                verdict.setdefault((arm, w), []).append((f1, f2, f3))
            s_lines.append(row)
    yn = lambda v, i: "[" + ", ".join("yes" if x[i] else "no" for x in v) + "]"  # noqa: E731
    v_lines = ["F1: T1 passes (>= 50% and >= 3x control).  F2: rounds 2-5 recover at least half of the gap between none "
               "and clear notes.  F3: rounds 2-5 at least keep-last-turn's minus 3 points."]
    stands = {}
    for (arm, w), v in verdict.items():
        v_lines.append(f"{arm:6s} W={w:3d}: F1 {yn(v, 0)}  F2 {yn(v, 1)}  F3 {yn(v, 2)}")
        if len(v) == 3 and all(x[0] and x[2] for x in v):
            stands.setdefault(arm, []).append(w)
    v_lines.append("")
    for arm in cp.ARMS:
        ws = stands.get(arm)
        v_lines.append(f"{arm:6s}: a short notebook stands in for the turn tags (F1 and F3 on all three seeds): "
                       + (", ".join(f"W={w}" for w in ws) if ws else "no W"))
    v_lines.append(f"W = 256 repeats crowd probe 3's T1: largest difference {max(repro) if repro else float('nan'):.2f} points")
    text = "\n".join(["CROWD PROBE 4: A SHORTER NOTEBOOK, WITH NO TURN BOUNDARIES (crowd_probe4.py; pass_marks_crowd_probe4.txt)",
                      "The notebook keeps the last W heard characters, at every step (a turn writes about 100-150 notes).",
                      ""] + t1_lines + [""] + s_lines + [""] + v_lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text, end="")


def check(dev, arm):
    fails = []

    def ck(ok, msg):
        print(f"selftest {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(msg)

    net, vocab = cp.load(arm, 1, dev)
    T = cp.new_pairings()
    unique, _ = cp.plans(T, 1)
    qs = [unique[0][0]["q"], unique[1][0]["q"]]
    # 1. with 256 slots the new stepper steps as remember.py's: the same answers, the same whole-number state (notes
    #    kept, positions, pauses) and the other numbers within 1e-3. (12 Dec, 3:53 pm: first asked for bit-for-bit
    #    equality, which L2-dtU failed while H and H-dt passed; remember.py's own stepper run twice is shown beside it
    #    as the yardstick of the card's own rounding.)
    runs = []
    for st in (rm.Stepper(net, 2, dev), rm.Stepper(net, 2, dev), WStepper(net, 2, dev, ring=rm.NOTES)):
        rm.feed_question(st, vocab, qs, dev, 0)
        said = rm.say(st, vocab, dev, torch.Generator(device=dev).manual_seed(5))
        runs.append((st.st, said))

    def gap(x, y):
        whole = all(torch.equal(x[k], y[k]) for k in x if not torch.is_floating_point(x[k]))
        d = max((float((x[k].double() - y[k].double()).abs().max()) for k in x if torch.is_floating_point(x[k])),
                default=0.0)
        return whole, d

    (w0, d0), (w1, d1) = gap(runs[0][0], runs[1][0]), gap(runs[0][0], runs[2][0])
    ck(set(runs[0][0]) == set(runs[2][0]) and runs[0][1] == runs[2][1] and w1 and d1 <= 1e-3,
       f"{arm}: with 256 slots the new stepper steps as remember.py's: the same answers and whole-number state "
       f"({'yes' if w1 else 'no'}), other numbers within {d1:.1e} (remember.py's own stepper run twice: same answers "
       f"{'yes' if runs[0][1] == runs[1][1] else 'no'}, whole-number state {'yes' if w0 else 'no'}, within {d0:.1e}; "
       f"{int(runs[0][0]['pos'][0])} notes)")
    # 2. a teacher-forced text: 32 slots hold exactly the last 32 notes, in order; until the 32nd note the 32-slot and
    #    256-slot notebooks step alike
    text = "Q: " + qs[0] + "\nA: " + qs[1] + "\n"
    ids = torch.from_numpy(np.asarray(vocab.encode(text))).to(dev).long()
    w32, w256 = WStepper(net, 1, dev, ring=32), WStepper(net, 1, dev, ring=rm.NOTES)
    written, early = [], 0.0
    for j in range(len(ids)):
        ch = ids[j:j + 1]
        w32.feed(ch)
        w256.feed(ch)
        n = int(w32.st["pos"][0])
        written.append(w32.st["keys"][0, (n - 1) % 32].clone())
        if n <= 32:
            for k in w32.st:
                x = w256.st[k][:, :32] if k in ("keys", "vals", "valid", "nxt") else w256.st[k]
                early = max(early, float((x.double() - w32.st[k].double()).abs().max()))
    N = len(ids)
    held = [N - 1 - ((N - 1 - s) % 32) for s in range(32)]
    order = (int(w32.st["pos"][0]) == N and bool(w32.st["valid"][0].all())
             and all(torch.equal(w32.st["keys"][0, s], written[held[s]]) for s in range(32)))
    ck(order and early <= 1e-3 and N > 40,
       f"{arm}: with 32 slots the notebook holds exactly the last 32 of {N} notes, in order; until the 32nd note it "
       f"steps as the 256-slot one (largest difference {early:.1e})")
    # 3. T1 with 256 slots repeats crowd probe 3's "none"
    t1 = followups(net, vocab, dev, 1, rm.NOTES)
    ref = json.loads((cp3.OUT / f"{arm}_s1.json").read_text(encoding="utf-8"))["T1_none"]
    ck(abs(t1["named_pct"] - ref["named_pct"]) <= 0.5 and abs(t1["control_pct"] - ref["control_pct"]) <= 0.5,
       f"{arm}: T1 with 256 slots repeats crowd probe 3 (named {t1['named_pct']}%, control {t1['control_pct']}%; "
       f"crowd probe 3: {ref['named_pct']}%, {ref['control_pct']}%)")
    # 4. a short conversation runs with 32 slots
    s = session(net, vocab, dev, 1, [p[:3] for p in unique[:4]], 32, rnd=3)
    ck(len(s["per_turn"]) == 3 and all(0.0 <= v <= 100.0 for v in s["per_turn"]),
       f"{arm}: a 3-turn conversation runs with 32 slots (naming by turn {s['per_turn']})")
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
        sys.exit(0 if check(dev, a.arm) else 1)
    if a.cmd == "run":
        run(a.arm, a.seed, dev)
    else:
        digest()
    print("exit=0", flush=True)


if __name__ == "__main__":
    main()
