"""What does v1 draw when asked for a picture it never practised? (16 December 2026)
Written by Claude (an AI assistant made by Anthropic). A look at finished networks, not a marked test: it trains
nothing and no pass mark rests on it.

v1 (set run2 of circuit_v1_long.py; pass_marks_v1_run2.txt, NOTES 3 and 4) draws every picture it practised and
misses the eight that desk_world.py holds back. Its test says how often. This script says how: each held-back
picture is asked for twice from rest, named in the request ("Draw a big line going up.") and from memory ("My
picture is a big line going up." then "Draw my picture."), and what comes back is sorted into
  right          the picture's own steps
  other size     the same legs in the same order with the other size's length: the practised picture that
                 differs from the one asked in its size alone
  mixed legs     the same legs in the same order, their lengths neither all one size nor all the other
  other picture  the steps of some other picture of desk_world
  other steps    pen steps that are no picture of desk_world
  not steps      a reply that is not a drawing
The same is done for the eight practised pictures that differ from the held-back ones in size alone, as a check
that the sorting calls a right drawing right.

usage (from lane_bench/; the networks must be where circuit_v1.net_path looks):
  python -I -B -u circuit_v1_heldback_look.py check
  python -I -B -u circuit_v1_heldback_look.py run [--set run2 --arm CF --seeds 1,2,3]
It writes results/circuit_v1/<set>/heldback_look.json.
"""
import argparse
import json
import sys
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import desk_world as dw  # noqa: E402

KINDS = ("right", "other size", "mixed legs", "other picture", "other steps", "not steps")


def legs(steps):
    """A drawing as its legs: [(direction, length), ...]."""
    return [(d, len(list(g))) for d, g in groupby(steps)]


def sibling(p):
    """The picture that differs from p in its size alone (desk_world has two sizes)."""
    return (1 - p[0], p[1], p[2])


def sort_reply(p, reply):
    """Which of KINDS the reply to a request for picture p is, and for 'other picture' which one."""
    want = dw.strokes(p)
    if reply == want:
        return "right", None
    if not reply or not set(reply) <= set(dw.STEPS):
        return "not steps", None
    if reply == dw.strokes(sibling(p)):
        return "other size", dw.words(sibling(p))
    got, own = legs(reply), legs(want)
    if [d for d, _ in got] == [d for d, _ in own]:
        return "mixed legs", [n for _, n in got]
    other = [q for q in dw.PICTURES if dw.strokes(q) == reply]
    if other:
        return "other picture", dw.words(other[0])
    return "other steps", None


def look(arm, pictures):
    """Each picture asked for from rest, named and from memory. Returns one row a picture and way."""
    import circuit_lang as cl
    rows = []
    for p in pictures:
        w = dw.words(p)
        named = cl.say(arm, [f"Draw {w}."])[0]
        echo, mem = cl.say(arm, [f"My picture is {w}.", "Draw my picture."])
        for how, reply in (("named", named), ("from memory", mem)):
            kind, what = sort_reply(p, reply)
            rows.append(dict(picture=w, how=how, want=dw.strokes(p), reply=reply, kind=kind, what=what,
                             echo_right=echo == f"Okay, your picture is {w}."))
    return rows


def run(set_, name, seeds):
    import circuit_v1 as v1
    import circuit_v1_long as vl
    out = {}
    held = sorted(dw.HELD)
    for seed in seeds:
        arm = vl.load(set_, name, seed)
        arm.net.eval()
        try:
            out[str(seed)] = dict(held_back=look(arm, held), practised_siblings=look(arm, [sibling(p) for p in held]))
        finally:
            v1.unpoint()
        for group, rows in out[str(seed)].items():
            for how in ("named", "from memory"):
                tally = {k: sum(r["kind"] == k for r in rows if r["how"] == how) for k in KINDS}
                print(f"[{set_} {name}_s{seed}] {group}, {how}: " + ", ".join(f"{k} {n}" for k, n in tally.items() if n),
                      flush=True)
    path = v1.OUT / set_ / "heldback_look.json"
    path.write_text(json.dumps(dict(set=set_, arm=name, seeds=list(seeds), kinds=KINDS, rows=out), indent=1))
    print(f"written: {path.relative_to(HERE)}")


def check():
    ok = True

    def tell(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    p = sorted(dw.HELD)[0]
    want, sib = dw.strokes(p), dw.strokes(sibling(p))
    own = legs(want)
    mixed = "".join(d * (n if i else legs(sib)[0][1]) for i, (d, n) in enumerate(own)) if len(own) > 1 else None
    other = next(q for q in dw.PICTURES if q[1] != p[1])
    tell("1. the sorting: the picture's own steps are right, its size-sibling's are the other size, legs of both "
         "lengths are mixed legs, another picture's steps are another picture, loose steps are other steps, words "
         "are not steps",
         sort_reply(p, want)[0] == "right" and sort_reply(p, sib)[0] == "other size"
         and (mixed is None or sort_reply(p, mixed)[0] == "mixed legs")
         and sort_reply(p, dw.strokes(other))[0] == "other picture" and sort_reply(p, "6286")[0] in ("other steps", "mixed legs")
         and sort_reply(p, "I don't know.")[0] == "not steps" and sort_reply(p, "")[0] == "not steps",
         f"{dw.words(p)}: {want}; its sibling {dw.words(sibling(p))}: {sib}")
    tell("2. every held-back picture's size-sibling is a practised picture, and legs() reads a drawing back whole",
         all(sibling(q) not in dw.HELD for q in dw.HELD)
         and all("".join(d * n for d, n in legs(dw.strokes(q))) == dw.strokes(q) for q in dw.PICTURES))
    print("selftest " + ("passed" if ok else "FAILED"), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run"])
    ap.add_argument("--set", default="run2")
    ap.add_argument("--arm", default="CF")
    ap.add_argument("--seeds", default="1,2,3")
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    run(a.set, a.arm, [int(s) for s in a.seeds.split(",")])


if __name__ == "__main__":
    main()
