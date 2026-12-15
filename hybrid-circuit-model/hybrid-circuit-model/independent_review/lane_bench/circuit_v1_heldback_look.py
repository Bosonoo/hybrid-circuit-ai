"""What does v1 draw when asked for a picture it never practised? (16 December 2026)
Written by Claude (an AI assistant made by Anthropic). A look at finished networks, not a marked test: it trains
nothing and no pass mark rests on it.

v1 (set run2 of circuit_v1_long.py; pass_marks_v1_run2.txt, NOTES 3 and 4) draws every picture it practised and
misses the eight that desk_world.py holds back. Its test says how often. This script says how: each held-back
picture is asked for twice from rest, named in the request ("Draw a big line going up.") and from memory ("My
picture is a big line going up." then "Draw my picture."), and what comes back is sorted into
  right          the picture's own steps
  other size     the same shape going the same way at another size
  mixed legs     the same legs in the same order, their lengths not those of any one size
  other picture  the steps of some other picture of the set's world (and which of its words differ)
  other steps    pen steps that are no picture of that world
  not steps      a reply that is not a drawing
The same is done for as many practised pictures that differ from the held-back ones in size alone, as a check
that the sorting calls a right drawing right. A set's own picture world is used (circuit_v1_long.world_of). In
picture world 3 a drawing from memory says the picture first: its steps are sorted as above, and beside them it
is noted whether the words said were the picture's own and whether the steps are those of the words said.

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

import desk_world as dw  # noqa: E402  (a set of picture world 2 swaps in desk_world2: use_world below)

KINDS = ("right", "other size", "mixed legs", "other picture", "other steps", "not steps")
WORDS = ("size", "shape", "way")


def use_world(module):
    global dw
    dw = module


def legs(steps):
    """A drawing as its legs: [(direction, length), ...]."""
    return [(d, len(list(g))) for d, g in groupby(steps)]


def sibling(p):
    """A practised picture that differs from p in its size alone: the next size up, round to the smallest."""
    n = len(dw.SIZES)
    return next(q for q in (((p[0] + i) % n, p[1], p[2]) for i in range(1, n)) if q not in dw.HELD)


def steps_in(reply):
    """The pen steps of a reply and the words before them: ("", steps) for a plain drawing, (words, steps) where
    the picture is said first (picture world 3), ("", "") where there are no steps."""
    head, sep, tail = (reply or "").rpartition(": ")
    if tail and set(tail) <= set(dw.STEPS):
        return (head if sep else ""), tail
    return "", ""


def sort_reply(p, reply):
    """Which of KINDS the steps of the reply to a request for picture p are; and what they are: for another
    picture its words and which of the three words differ, for mixed legs their lengths."""
    want = dw.strokes(p)
    reply = steps_in(reply)[1]
    if reply == want:
        return "right", None
    if not reply:
        return "not steps", None
    other = [q for q in dw.PICTURES if dw.strokes(q) == reply]
    if other:
        q = other[0]
        differ = [w for w, a, b in zip(WORDS, p, q) if a != b]
        return ("other size" if differ == ["size"] else "other picture"), dict(drew=dw.words(q), differ=differ)
    got, own = legs(reply), legs(want)
    if [d for d, _ in got] == [d for d, _ in own]:
        return "mixed legs", [n for _, n in got]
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
            said, steps = steps_in(reply)
            row = dict(picture=w, how=how, want=dw.strokes(p), reply=reply, kind=kind, what=what,
                       echo_right=echo == f"Okay, your picture is {w}.")
            if said:                                         # picture world 3, from memory: the words said, then the steps
                them = [q for q in dw.PICTURES if said == f"Your picture is {dw.words(q)}"]
                row.update(said_right=said == f"Your picture is {w}", steps_fit_words=bool(them) and dw.strokes(them[0]) == steps)
            rows.append(row)
    return rows


def run(set_, name, seeds):
    import circuit_v1 as v1
    import circuit_v1_long as vl
    vl.use_world(vl.world_of(set_))
    use_world(vl.dw)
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
                mine = [r for r in rows if r["how"] == how]
                tally = {k: sum(r["kind"] == k for r in mine) for k in KINDS}
                swap = {w: sum(r["kind"] == "other picture" and r["what"]["differ"] == [w] for r in mine) for w in WORDS}
                print(f"[{set_} {name}_s{seed}] {group}, {how} ({len(mine)}): " + ", ".join(f"{k} {n}" for k, n in tally.items() if n)
                      + ("; another picture differing in one word: " + ", ".join(f"{w} {n}" for w, n in swap.items() if n)
                         if any(swap.values()) else "")
                      + (f"; the words said first were right {sum(r['said_right'] for r in mine if 'said_right' in r)} times and "
                         f"the steps fitted the words said {sum(r['steps_fit_words'] for r in mine if 'said_right' in r)} times"
                         if any("said_right" in r for r in mine) else ""), flush=True)
    path = v1.OUT / set_ / "heldback_look.json"
    path.write_text(json.dumps(dict(set=set_, arm=name, world=vl.WORLD, seeds=list(seeds), kinds=KINDS, rows=out), indent=1))
    print(f"written: {path.relative_to(HERE)}")


def check():
    ok = True

    def tell(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    import desk_world2
    good1, good2, note = True, True, ""
    for world in (sys.modules["desk_world"], desk_world2):
        use_world(world)
        p = next(q for q in sorted(dw.HELD) if len(legs(dw.strokes(q))) > 1)
        want, sib = dw.strokes(p), dw.strokes(sibling(p))
        own = legs(want)
        mixed = "".join(d * (n if i else legs(sib)[0][1]) for i, (d, n) in enumerate(own))
        other = next(q for q in dw.PICTURES if q[1] != p[1] and q[0] == p[0] and q[2] == p[2])
        far = next(q for q in dw.PICTURES if q[1] != p[1] and q[2] != p[2])
        good1 &= sort_reply(p, want)[0] == "right" and sort_reply(p, sib) == ("other size", dict(drew=dw.words(sibling(p)), differ=["size"])) \
            and sort_reply(p, mixed)[0] == "mixed legs" \
            and sort_reply(p, dw.strokes(other)) == ("other picture", dict(drew=dw.words(other), differ=["shape"])) \
            and sort_reply(p, dw.strokes(far))[0] == "other picture" and "way" in sort_reply(p, dw.strokes(far))[1]["differ"] \
            and sort_reply(p, "62862")[0] == "other steps" \
            and steps_in(f"Your picture is {dw.words(p)}: {want}") == (f"Your picture is {dw.words(p)}", want) \
            and sort_reply(p, f"Your picture is {dw.words(p)}: {want}")[0] == "right" and steps_in("Hello!") == ("", "") \
            and sort_reply(p, "I don't know.")[0] == "not steps" and sort_reply(p, "")[0] == "not steps"
        good2 &= all(sibling(q) not in dw.HELD and sibling(q)[1:] == q[1:] and sibling(q)[0] != q[0] for q in dw.HELD) \
            and all("".join(d * n for d, n in legs(dw.strokes(q))) == dw.strokes(q) for q in dw.PICTURES)
        note += f"{len(dw.HELD)} held back of {len(dw.PICTURES)}; "
    use_world(sys.modules["desk_world"])
    tell("1. the sorting, in both picture worlds: the picture's own steps are right, a size-sibling's are the other "
         "size, legs of two lengths are mixed legs, another picture's steps are another picture with the words that "
         "differ, loose steps are other steps, words are not steps", good1, note.rstrip("; "))
    tell("2. every held-back picture has a practised picture that differs in size alone, and legs() reads a drawing "
         "back whole", good2)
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
