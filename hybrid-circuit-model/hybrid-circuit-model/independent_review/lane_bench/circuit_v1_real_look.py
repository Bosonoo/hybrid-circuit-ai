"""What does a network of picture world 9 do with a real thing? (16 December 2026)
Written by Claude (an AI assistant made by Anthropic). A look at finished networks, not a marked test: it trains
nothing and no pass mark rests on it. It was written after pass_marks_v1_pilot8.txt and before any run of that pilot.

desk_world9.py shows a network steps, a drawing's (clean) or a real thing's (rough: bumps in some legs), and asks it
to name them or to draw its own clean drawing of them. Its test says how often the whole reply is right. This script
says which part goes wrong when it is not. A fixed list of things, the same for every network, chosen by rule and a
fixed seed and apart from any network: the held-back pictures that are not tiny, as many practised pictures that
differ from those in size alone, and as many practised paths. Each is made real once. From rest, each line in a
session of its own, a network is typed
  What is this: <the clean steps>?        a drawing shown
  What is this: <the real steps>?         the real thing shown
  Draw this: <the real steps>.            its own drawing of the real thing
and each reply is sorted.
  a thing named:    right | real wrong (the rest right; the word real is there for a drawing, or missing for a real
                    thing) | legs right, name wrong (the legs' letters right) | other
  its own drawing:  right | steps right, legs said wrong | bumps copied (the real steps given back) | bumps left in
                    (some other steps with a bump in them) | these legs, other lengths (clean steps along the right
                    headings) | other legs (clean steps along other headings) | not steps
Beside each: whether the word real was said, and whether the legs' letters said were the thing's own.

A set of picture world 10 (desk_world10.py: the same turns, half as many; pass_marks_v1_pilot9.txt) is looked at
the same way: the list, the lines typed and the sorting are those above, unchanged, so its counts stand beside
pilot 8's. That was added on 16 December after pilot 8's look and before any run of pilot 9; for a set of world 9
the file written is the same to the byte as before.

usage (from lane_bench/; the networks must be where circuit_v1.net_path looks):
  python -I -B -u circuit_v1_real_look.py check
  python -I -B -u circuit_v1_real_look.py run [--set pilot8_w9_cfb --arm CFB --seeds 1,2,3]
It writes results/circuit_v1/<set>/real_look.json.
"""
import argparse
import json
import random
import sys
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import desk_world9 as dw  # noqa: E402

SEED = 20261216                                              # the list's own seed: no network's, no run's
NAMED = ("right", "real wrong", "legs right, name wrong", "other")
OWN = ("right", "steps right, legs said wrong", "bumps copied", "bumps left in", "these legs, other lengths",
       "other legs", "not steps")
GROUPS = ("held-back picture", "practised picture", "practised path")


def things():
    """The fixed list: [(group, size, headings, clean steps, real steps)]. The same on every machine and run."""
    t, r, n = dw._text, random.Random(SEED), len(dw.SIZES)
    big = [s for s in range(n) if dw.SIZES[s][1] >= 3]       # nothing tiny is real
    held = [p for p in sorted(dw.HELD) if p[0] in big]
    sibs = [next(q for q in (((p[0] + i) % n, p[1], p[2]) for i in range(1, n)) if q[0] in big and q not in dw.HELD)
            for p in held]
    paths = sorted((s, hs) for hs in dw.UNNAMED for s in big if not t.path_held(s, hs)[0])
    rows = [(GROUPS[0], p[0], t.heads_of(p)) for p in held] + [(GROUPS[1], p[0], t.heads_of(p)) for p in sibs] \
        + [(GROUPS[2], s, hs) for s, hs in r.sample(paths, len(held))]
    return [(g, s, tuple(hs), "".join(dw.STEPS[h] * dw.SIZES[s][1] for h in hs), dw.rough(dw.SIZES[s][1], hs, r))
            for g, s, hs in rows]


def legs(steps):
    """Steps as their legs: [(direction, length), ...]."""
    return [(d, len(list(g))) for d, g in groupby(steps)]


def sort_named(reply, want):
    """Which of NAMED a reply to steps shown is; want is the right reply."""
    real = ": a real " in want
    if reply == want:
        return "right"
    if reply == (want.replace(": a real ", ": a ", 1) if real else want.replace(": a ", ": a real ", 1)):
        return "real wrong"
    if ": " in reply and reply.split(": ")[0] == want.split(": ")[0]:
        return "legs right, name wrong"
    return "other"


def sort_own(reply, want, real_steps):
    """Which of OWN a reply to "Draw this: <real steps>." is; want is the right reply (the legs' letters, the clean
    steps)."""
    if reply == want:
        return "right"
    steps, clean = reply.split(": ")[-1], want.split(": ")[-1]
    if not steps or not set(steps) <= set(dw.STEPS):
        return "not steps"
    if steps == clean:
        return "steps right, legs said wrong"
    if steps == real_steps:
        return "bumps copied"
    if dw._smooth(steps) != steps:
        return "bumps left in"
    if [d for d, _ in legs(steps)] == [d for d, _ in legs(clean)]:
        return "these legs, other lengths"
    return "other legs"


def look(arm):
    """Every thing of the list typed to one network. Returns a row a thing."""
    import circuit_lang as cl
    rows = []
    for group, s, hs, clean, real in things():
        want = dict(clean=dw.seen(s, hs), real=dw.seen(s, hs, True), own=dw._text.drawn(dw.SIZES[s][1], hs))
        got = dict(clean=cl.say(arm, [dw.SEE[0].format(s=clean)])[0], real=cl.say(arm, [dw.SEE[0].format(s=real)])[0],
                   own=cl.say(arm, [dw.SHOW[0].format(s=real)])[0])
        letters = want["own"].split(": ")[0]
        rows.append(dict(group=group, name=dw.name_of(s, hs), clean=clean, real=real, want=want, got=got,
                         kind=dict(clean=sort_named(got["clean"], want["clean"]), real=sort_named(got["real"], want["real"]),
                                   own=sort_own(got["own"], want["own"], real)),
                         says_real=dict(clean=": a real " in got["clean"], real=": a real " in got["real"]),
                         legs_right={k: ": " in got[k] and got[k].split(": ")[0] == letters for k in got}))
    return rows


def tally(rows):
    """Printed lines for one network's rows: by group, each of the three lines typed."""
    out = []
    for g in GROUPS:
        mine = [r for r in rows if r["group"] == g]
        for k, kinds, label in (("clean", NAMED, "a drawing shown"), ("real", NAMED, "the real thing shown"),
                                ("own", OWN, "its own drawing of the real thing")):
            n = {c: sum(r["kind"][k] == c for r in mine) for c in kinds}
            out.append(f"{g}s ({len(mine)}), {label}: " + ", ".join(f"{c} {v}" for c, v in n.items() if v)
                       + (f"; said real {sum(r['says_real'][k] for r in mine)} times" if k != "own" else "")
                       + f"; the legs' letters right {sum(r['legs_right'][k] for r in mine)} times")
    return out


def run(set_, name, seeds):
    import circuit_v1 as v1
    import circuit_v1_long as vl
    world = vl.world_of(set_)
    assert world in vl.REAL_WORLDS, f"set {set_} is of picture world {world}: this look is for worlds {vl.REAL_WORLDS}"
    vl.use_world(world)
    out = {}
    for seed in seeds:
        arm = vl.load(set_, name, seed)
        arm.net.eval()
        try:
            out[str(seed)] = look(arm)
        finally:
            v1.unpoint()
        for line in tally(out[str(seed)]):
            print(f"[{set_} {name}_s{seed}] {line}", flush=True)
    path = v1.OUT / set_ / "real_look.json"
    path.write_text(json.dumps(dict(set=set_, arm=name, world=world, seeds=list(seeds), list_seed=SEED, named=NAMED, own=OWN,
                                    rows=out), indent=1))
    print(f"written: {path.relative_to(HERE) if HERE in path.parents else path.name}")


def check():
    ok = True

    def tell(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    t, rows = dw._text, things()
    by = {g: [r for r in rows if r[0] == g] for g in GROUPS}
    n = len(by[GROUPS[0]])
    pics = {(s, hs): p for p in dw.PICTURES for s, hs in [(p[0], t.heads_of(p))]}
    held, sibs = [pics[(r[1], r[2])] for r in by[GROUPS[0]]], [pics[(r[1], r[2])] for r in by[GROUPS[1]]]
    good1 = n == len(by[GROUPS[1]]) == len(by[GROUPS[2]]) > 0 and rows == things() \
        and set(held) == {p for p in dw.HELD if dw.SIZES[p[0]][1] >= 3} \
        and all(q not in dw.HELD and q[1:] == p[1:] and q[0] != p[0] for p, q in zip(held, sibs)) \
        and all(r[2] in dw.UNNAMED and not t.path_held(r[1], r[2])[0] for r in by[GROUPS[2]]) \
        and len({(r[1], r[2]) for r in rows}) == len(rows) and all(dw.SIZES[r[1]][1] >= 3 for r in rows)
    tell("1. the list is the same each time it is made: the held-back pictures that are not tiny, as many practised "
         "pictures that differ from them in size alone, as many practised paths that are no shape's, no thing twice",
         good1, f"{n} of each")
    good2 = all(real != clean and dw._smooth(real) == clean and dw._BUMP.search(real)
                and dw._named(real) == dw.seen(s, hs, True) and dw._named(clean) == dw.seen(s, hs)
                and dw._own_drawing(real) == t.drawn(dw.SIZES[s][1], hs) and len(real) <= 60
                for _, s, hs, clean, real in rows)
    tell("2. every real thing of the list has a bump and reads back to its clean steps, and the right replies are "
         "the same worked out two ways (from the thing, and from its steps alone)", good2)
    g, s, hs, clean, real = by[GROUPS[1]][0]
    w_clean, w_real, w_own = dw.seen(s, hs), dw.seen(s, hs, True), t.drawn(dw.SIZES[s][1], hs)
    other = next(r for r in by[GROUPS[1]] if r[2] != hs and len(r[2]) == len(hs))
    letters = w_own.split(": ")[0]
    short = "".join(d * (k - 1) for d, k in legs(clean))
    good3 = sort_named(w_clean, w_clean) == "right" and sort_named(w_real, w_real) == "right" \
        and sort_named(w_real, w_clean) == "real wrong" and sort_named(w_clean, w_real) == "real wrong" \
        and sort_named(letters + ": a real " + dw.name_of(other[1], other[2])[2:] + ".", w_real) == "legs right, name wrong" \
        and sort_named(dw.seen(other[1], other[2], True), w_real) == "other" and sort_named("I don't know.", w_real) == "other" \
        and sort_named("", w_clean) == "other" \
        and sort_own(w_own, w_own, real) == "right" and sort_own("x: " + clean, w_own, real) == "steps right, legs said wrong" \
        and sort_own(clean, w_own, real) == "steps right, legs said wrong" \
        and sort_own(letters + ": " + real, w_own, real) == "bumps copied" \
        and sort_own(letters + ": " + dw.rough(dw.SIZES[other[1]][1], other[2], random.Random(1)), w_own, real) == "bumps left in" \
        and sort_own(letters + ": " + short, w_own, real) == "these legs, other lengths" \
        and sort_own(letters + ": " + other[3], w_own, real) == "other legs" \
        and sort_own("I don't know.", w_own, real) == "not steps" and sort_own("", w_own, real) == "not steps" \
        and sort_own(w_real, w_own, real) == "not steps"
    tell("3. the sorting: a right reply is right; the word real missing or wrongly there is told from a wrong name; "
         "the real steps given back are bumps copied, other rough steps are bumps left in, clean steps along the "
         "right headings at another length and along other headings are told apart; words are not steps", good3)
    fake = [dict(group=r[0], kind=dict(clean="right", real="real wrong", own="bumps copied"),
                 says_real=dict(clean=False, real=False), legs_right=dict(clean=True, real=True, own=True)) for r in rows]
    lines = tally(fake)
    good4 = len(lines) == 9 and all(f"({n})" in ln for ln in lines) and sum("bumps copied" in ln for ln in lines) == 3 \
        and sum(f"real wrong {n}" in ln for ln in lines) == 3
    tell("4. the tally prints a line for each group and each of the three lines typed", good4)
    import desk_world10 as dw10
    good5 = dw10.HELD == dw.HELD and dw10.SIZES == dw.SIZES and dw10.UNNAMED == dw.UNNAMED and dw10.P_NEW < dw.P_NEW \
        and all(dw10.seen(s, hs) == dw.seen(s, hs) and dw10.seen(s, hs, True) == dw.seen(s, hs, True)
                and dw10._text.drawn(dw10.SIZES[s][1], hs) == t.drawn(dw.SIZES[s][1], hs)
                and dw10._named(real) == dw._named(real) and dw10._own_drawing(real) == dw._own_drawing(real)
                for _, s, hs, clean, real in rows)
    tell("5. picture world 10 (desk_world10.py) has the same pictures, held-back pictures, paths and right replies "
         "for every thing of the list as world 9, and fewer of the new turns", good5)
    print("selftest " + ("passed" if ok else "FAILED"), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run"])
    ap.add_argument("--set", default="pilot8_w9_cfb")
    ap.add_argument("--arm", default="CFB")
    ap.add_argument("--seeds", default="1,2,3")
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    run(a.set, a.arm, [int(s) for s in a.seeds.split(",")])


if __name__ == "__main__":
    main()
