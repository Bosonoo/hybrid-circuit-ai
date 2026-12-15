"""v1: one network that talks and draws (15 December 2026). Written by Claude (an AI assistant made by Anthropic).
The page it serves: shared_board/claude/V1_SPEC.md. Pass marks: one file a run-set, named in its --marks.

One network, one state, one practice run on everything at once. The text is desk_world.py's: talk_world.py's typed
conversations with a picture in them. The person tells things, changes them and asks; one of the things is a
picture, and "Draw my picture." is answered with pen steps, one a beat, as any other reply is given in letters.
So the hand's lines are driven as the key lines are, and a drawing is learned as a reply is.

Nothing here is a new circuit. The arms are circuit_lang3.py's and circuit_lang5.py's (C the cascade, CH with
memory cells, CA with lookup cells, CT, CM, GRU), built at the size asked for, with this text's 65 symbols in
place of talk_world's 61. Practice is circuit_lang3.practice, on stretches of 256 characters or, as circuit_lang4.py
does it, of 1,024. This script points those scripts at the new text (for this process only), adds the scores a
drawing needs, and keeps its own results.

A run is named by its set (--set, say "pilot1"), arm and seed. A set fixes the size, the stretch and the updates.

usage (from lane_bench/):
  python -I -B -u circuit_v1.py check
  python -I -B -u circuit_v1.py run --set pilot1 --arm C --seed 1 --lr 0.125 [--numbers 1000000] [--stretch 256]
                                    [--updates 6000] [--own 0.005] [--tag rate --stop 600]
  python -I -B -u circuit_v1.py digest --set pilot1
  python -I -B -u circuit_v1.py say --set pilot1 --arm C --seed 1 "My picture is a big line going up." "Draw my picture."
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang as cl  # noqa: E402
import circuit_lang3 as c3  # noqa: E402
import circuit_lang4 as c4  # noqa: E402
import circuit_lang5 as c5  # noqa: E402
import desk_world as dw  # noqa: E402
import talk_world as tw  # noqa: E402

OUT = HERE / "results" / "circuit_v1"
ARMS = c3.ARMS + c5.ARMS
DRAW, PIC, OUTRIGHT = dw.TURNS.index("draw"), dw.SKILLS.index("picture"), dw.SKILLS.index("draw")
SAMPLE = ["Hello.", "My dog's name is Rex.", "My picture is a small left square going right.",
          "The ball is under the left cup.", "What is my dog's name?", "Draw my picture.",
          "I swap the left cup and the right cup.", "No, my picture is a big zigzag going up.", "Where is the ball?",
          "What is my picture?", "Draw my picture.", "Draw a small right hook going down.", "Where do I live?"]
SAMPLE_WANT = ["Hello!", "Okay, your dog's name is Rex.", "Okay, your picture is a small left square going right.",
               "Okay, the ball is under the left cup.", "Your dog's name is Rex.", "666888444222", "Okay.",
               "Okay, your picture is a big zigzag going up.", "The ball is under the right cup.",
               "Your picture is a big zigzag going up.", "888888444444888888444444", "222444888", "I don't know."]
_BASE = {}
TOY = None                                                   # the selftest's (readers, characters) in place of a stretch's


def point(numbers=None, stretch=256, updates=None):
    """Point circuit_lang, circuit_lang3, circuit_lang4 and circuit_lang5 at desk_world's text and at this run's
    size, stretch and length. For this process only; `unpoint` puts everything back."""
    if not _BASE:
        _BASE.update(cl_tw=cl.tw, c3_tw=c3.tw, c4_tw=c4.tw, c5_tw=c5.tw, cl_V=cl.V, c3_V=c3.V, c5_V=c5.V,
                     target=c3.TARGET, updates=c3.UPDATES, B=c3.B, L=c3.L, p=c3.P_RESTART, cl_L=cl.L,
                     sample=cl.SAMPLE, want=cl.SAMPLE_WANT)
    cl.tw = c3.tw = c4.tw = c5.tw = dw
    cl.V = c3.V = c5.V = dw.V
    cl.SAMPLE, cl.SAMPLE_WANT = SAMPLE, SAMPLE_WANT
    c3.TARGET = numbers or _BASE["target"]
    c3.UPDATES = updates or _BASE["updates"]
    assert stretch in (256, 1024), "a stretch is 256 or 1,024 characters"
    c3.B, c3.L, c3.P_RESTART = (_BASE["B"], _BASE["L"], _BASE["p"]) if stretch == 256 else \
        (c4.WB, c4.WL, _BASE["p"] * c4.WL / _BASE["L"])
    if TOY:
        c3.B, c3.L = TOY


def unpoint():
    if _BASE:
        cl.tw, c3.tw, c4.tw, c5.tw = _BASE["cl_tw"], _BASE["c3_tw"], _BASE["c4_tw"], _BASE["c5_tw"]
        cl.V, c3.V, c5.V = _BASE["cl_V"], _BASE["c3_V"], _BASE["c5_V"]
        c3.TARGET, c3.UPDATES = _BASE["target"], _BASE["updates"]
        c3.B, c3.L, c3.P_RESTART = _BASE["B"], _BASE["L"], _BASE["p"]
        cl.SAMPLE, cl.SAMPLE_WANT = _BASE["sample"], _BASE["want"]


def drawings(rows):
    """Per cent of drawings right to the step. A row is a reply: desk_world's nine span columns and, last, whether
    every character of it was the arm's first choice. 'told': "Draw my picture.", the picture told earlier;
    'outright': the picture named in the request. 'new': one of the eight pictures practice never shows."""
    d = rows[:, 3] == DRAW
    told, out, new = d & (rows[:, 2] == PIC), d & (rows[:, 2] == OUTRIGHT), rows[:, 8] == 1
    gap = rows[:, 6]
    return dict(told=cl.pct(rows, told), n_told=int(told.sum()), outright=cl.pct(rows, out), n_outright=int(out.sum()),
                told_after_change=cl.pct(rows, told & (rows[:, 5] > 0)), told_no_change=cl.pct(rows, told & (rows[:, 5] == 0)),
                told_old=cl.pct(rows, told & ~new), told_new=cl.pct(rows, told & new), n_told_new=int((told & new).sum()),
                outright_old=cl.pct(rows, out & ~new), outright_new=cl.pct(rows, out & new),
                n_outright_new=int((out & new).sum()),
                gap={"1-2": cl.pct(rows, told & (gap <= 2)), "3-5": cl.pct(rows, told & (gap >= 3) & (gap <= 5)),
                     "6-10": cl.pct(rows, told & (gap >= 6) & (gap <= 10)), "11+": cl.pct(rows, told & (gap >= 11))})


def bench(arm, turns, st=None):
    """circuit_lang.bench on desk_world's test text, with the drawings' scores; from rest, or from the state st."""
    ids, spans = cl.test_text(turns)
    keep = arm.start
    if st is not None:
        arm.start = lambda Bn: st
    try:
        ok, bits = cl.right_chars(arm, ids)
    finally:
        arm.start = keep
    rows = cl.replies(ok, spans)
    res = cl.score(rows)
    res["bits"], res["draw"] = round(bits, 4), drawings(rows)
    return res


def net_path(set_, name, seed):
    return c3.NETS / f"v1_{set_}_{name}_s{seed}.pt"


def practice(name, seed, dev, lr0, own=None, stop=None):
    """circuit_lang3.practice with circuit_lang5's arms. lr0 is the circuit's rate; a clump's own numbers step at
    `own` (circuit_lang5 has it the other way round, so the two are handed over swapped)."""
    if name in c5.ARMS:
        assert own, "a clump's own rate is needed"
        keep = c5.circuit_rate
        c5.circuit_rate = lambda: lr0
        try:
            return c5.practice(name, seed, dev, own, stop=stop)
        finally:
            c5.circuit_rate = keep
    return c3.practice(name, seed, dev, lr0, stop=stop)


def run(set_, name, seed, dev, lr0, numbers, stretch, updates, own=None, tag="", stop=None):
    point(numbers, stretch, updates)
    try:
        out = OUT / set_
        out.mkdir(parents=True, exist_ok=True)
        arm, log, seconds, st = practice(name, seed, dev, lr0, own, stop)
        res = dict(set=set_, arm=name, seed=seed, lr=lr0, own_lr=own, updates=len(log) * 100, numbers=arm.numbers,
                   asked=numbers, size=arm.size, readers=c3.B, stretch=stretch, symbols=dw.V, log=log,
                   seconds=round(seconds, 1),
                   device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
        if not tag:
            st_all = st if c3.B == cl.TEST_B else c4.tile(st, cl.TEST_B)
            res["fresh"], res["long"] = bench(arm, dw.PRACTICE_TURNS), bench(arm, dw.LONG_TURNS)
            res["fresh_on"], res["long_on"] = bench(arm, dw.PRACTICE_TURNS, st_all), bench(arm, dw.LONG_TURNS, st_all)
            res["sample"] = cl.say(arm, SAMPLE)
            c3.NETS.mkdir(parents=True, exist_ok=True)
            torch.save(arm.net.state_dict(), net_path(set_, name, seed))
            torch.save(st, c3.NETS / f"v1_{set_}_{name}_s{seed}_state.pt")
        fname = f"{tag}{name}_s{seed}" + (f"_lr{lr0:g}" if tag else "")
        (out / f"{fname}.json").write_text(json.dumps(res, indent=1))
        if tag:
            print(f"[{set_} {fname}] practice bits, updates {len(log) * 100 - 99}-{len(log) * 100}: {log[-1]['bits']}", flush=True)
        else:
            f, d = res["fresh"], res["fresh"]["draw"]
            print(f"[{set_} {fname}] from rest: told {f['told']}% not-told {f['untold']}% long {res['long']['told']}% bits "
                  f"{f['bits']}; drawn from what was told {d['told']}%, asked outright {d['outright']}% (held-back "
                  f"pictures {d['outright_new']}%); carried on: told {res['fresh_on']['told']}%", flush=True)
    finally:
        unpoint()


def load(set_, name, seed, dev="cpu"):
    """A run's network as its practice left it. It leaves the other scripts pointed at desk_world's text, which a
    caller that goes on to type to the network needs; unpoint() puts them back."""
    r = json.loads((OUT / set_ / f"{name}_s{seed}.json").read_text())
    point(r["asked"], r["stretch"])
    arm = c5.Arm(name, seed, dev, target=r["asked"])
    arm.net.load_state_dict(torch.load(net_path(set_, name, seed), map_location=dev))
    return arm


# ------------------------------------------------------------------------------------ digest
def digest(set_):
    out = OUT / set_
    got = {(r["arm"], r["seed"]): r for r in (json.loads(p.read_text()) for p in sorted(out.glob("*_s?.json")))
           if "fresh" in r}
    rates = [json.loads(p.read_text()) for p in sorted(out.glob("rate*_lr*.json"))]
    L = [f"v1, set {set_} (circuit_v1.py; desk_world.py's text: talk_world's conversations with a picture in them).",
         "A reply is right only if every character of it is the arm's first choice; a drawing only if every pen step is.",
         "'told': questions in words about things the session told; 'not told': the right reply is \"I don't know.\". "
         "Drawings: 'from told' is \"Draw my picture.\", the picture told earlier; 'outright' names the picture in the "
         "request; 'held back': the eight pictures practice never shows.", ""]
    if rates:
        L.append("Short runs to choose a rate (not marked): practice bits a character over their last hundred updates")
        L += [f"  {r['arm']:4s} s{r['seed']} lr {r['lr']:<7g} {r['log'][-1]['bits']:.4f}  ({r['updates']} updates, "
              f"{r['seconds'] / max(r['updates'], 1):.3f} s/update)" for r in rates if r["log"]]
        L.append("")
    L.append("arm  seed  cells    numbers stretch updates     lr   bits | told not-told  long | drawn: from told  outright | "
             "held back: from told  outright | carried on: told  from told | s/update")
    for (a, s), r in sorted(got.items()):
        f, d, on = r["fresh"], r["fresh"]["draw"], r["fresh_on"]
        c = lambda v: "     -" if v is None else f"{v:6.2f}"  # noqa: E731
        L.append(f"{a:4s} {s:4d} {r['size']:6d} {r['numbers']:10,d} {r['stretch']:7d} {r['updates']:7d} {r['lr']:6g} "
                 f"{f['bits']:6.4f} | {c(f['told'])} {c(f['untold'])} {c(r['long']['told'])} | {c(d['told']):>16s} "
                 f"{c(d['outright']):>9s} | {c(d['told_new']):>20s} {c(d['outright_new']):>9s} | {c(on['told']):>16s} "
                 f"{c(on['draw']['told']):>10s} | {r['seconds'] / max(r['updates'], 1):8.3f}")
    for title, pick in (("Questions in words about things told, by thread", lambda r: r["fresh"]["thread"]),
                        ("The same, by the number of turns since the thing was last told or changed", lambda r: r["fresh"]["gap"]),
                        ("Drawn from what was told, by the number of turns since the picture was last told or changed",
                         lambda r: r["fresh"]["draw"]["gap"]),
                        ("Drawings, by kind", lambda r: {k: v for k, v in r["fresh"]["draw"].items()
                                                         if k not in ("gap",) and not k.startswith("n_")}),
                        ("How many replies each drawing figure rests on", lambda r: {k: v for k, v in r["fresh"]["draw"].items()
                                                                                    if k.startswith("n_")})):
        if got:
            cols = list(pick(next(iter(got.values()))))
            L += ["", f"{title} (fresh sessions, from rest)", "arm  seed " + " ".join(f"{c_:>17s}" for c_ in cols)]
            for (a, s), r in sorted(got.items()):
                d = pick(r)
                L.append(f"{a:4s} {s:4d} " + " ".join("                -" if d[c_] is None else
                                                      (f"{d[c_]:17d}" if isinstance(d[c_], int) else f"{d[c_]:17.2f}") for c_ in cols))
    for (a, s), r in sorted(got.items()):
        if s == 1:
            L += ["", f"A session typed to {a}, seed 1, from rest (the line typed; the right reply; its reply)"]
            for q, want, said in zip(SAMPLE, SAMPLE_WANT, r["sample"]):
                L += [f"  {q}", f"      right: {want}", f"      {a:5s}: {said}" + ("" if said == want else "    <- wrong")]
    text = "\n".join(L) + "\n"
    (out / "digest.txt").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def check(dev):
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    before = (cl.tw, c3.tw, cl.V, c3.V, c3.TARGET, c3.UPDATES, c3.B, c3.L, c3.P_RESTART, tuple(cl.SAMPLE))
    point(60_000, 1024, 40)
    X, Y, R = c3.practice_text(5, 3)
    heads = all(dw.decode(X[b, :3]) == "Q: " for b in range(c3.B))
    tell("1. pointed at the new text: practice reads desk_world's 65 symbols, 16 readers x 1,024 characters, every "
         "reader starting a session, and no held-back picture", X.shape == (16, 3 * 1024) and int(X.max()) < dw.V - 1
         and heads and c3.V == dw.V == 65 and not any(dw.words(p) in dw.decode(X[b]) for b in range(16) for p in dw.HELD)
         and any(set(dw.STEPS) & set(dw.decode(X[b])) for b in range(16)),
         f"restart chance {c3.P_RESTART:.3f} an update")
    arms = {}
    for name in ("C", "CH", "CA", "GRU"):
        arms[name] = c5.Arm(name, 2, "cpu", target=150_000 if name == "CA" else 60_000,
                            cal=torch.from_numpy(X[:, :c3.CAL_T3].astype(np.int64)))
    x = torch.from_numpy(X[:4, :48].astype(np.int64))
    shapes = all(a.run(x, a.start(4))[0].shape == (4, 48, 65) for a in arms.values())
    tell("2. every arm is built with 65 symbols in and 65 out", shapes and arms["C"].net.V == 65)
    unpoint()
    after = (cl.tw, c3.tw, cl.V, c3.V, c3.TARGET, c3.UPDATES, c3.B, c3.L, c3.P_RESTART, tuple(cl.SAMPLE))
    tell("3. unpointed, the other scripts are as they were", before == after and c3.tw is tw and c3.V == tw.V)
    rows = np.array([[0, 5, PIC, DRAW, 1, 0, 2, 0, 0, 1], [0, 5, PIC, DRAW, 1, 1, 7, 0, 1, 0],
                     [0, 5, OUTRIGHT, DRAW, 1, 0, 0, 0, 1, 1], [0, 5, OUTRIGHT, DRAW, 1, 0, 0, 0, 0, 0],
                     [0, 5, PIC, 2, 1, 0, 1, 0, 0, 1], [0, 5, 0, 2, 1, 0, 1, 0, 0, 0]])
    d = drawings(rows)
    point()
    s = cl.score(rows)
    unpoint()
    tell("4. a drawing's score counts drawings only, apart by where the picture came from, and a question in words "
         "about the picture is scored with the other questions", d["told"] == 50.0 and d["outright"] == 50.0
         and d["told_new"] == 0.0 and d["outright_new"] == 100.0 and d["told_after_change"] == 0.0 and d["gap"]["1-2"] == 100.0
         and d["gap"]["6-10"] == 0.0 and d["n_told"] == 2 and s["told"] == 50.0 and s["thread"]["picture"] == 100.0
         and s["thread"]["fact"] == 0.0)
    right = dw.reread("".join(f"Q: {q}\nA: {w}\n" for q, w in zip(SAMPLE, SAMPLE_WANT)))
    tell("5. the sample session's right replies are the ones an independent reading gives", all(a == w for a, w in right)
         and len(right) == len(SAMPLE))
    global OUT, TOY
    keep = (OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS)
    with tempfile.TemporaryDirectory() as tmp:
        OUT, c3.NETS, TOY = Path(tmp) / "res", Path(tmp) / "nets", (8, 64)
        cl.TEST_B, cl.TEST_CHARS = 8, 3000
        try:                                                 # toy runs end to end: 8 readers x 64 characters
            run("toy", "CH", 1, "cpu", 0.125, 60_000, 256, 100)
            run("toy", "CA", 1, "cpu", 0.125, 150_000, 1024, 100, own=0.005)
            run("toy", "C", 7, "cpu", 0.125, 60_000, 256, 100, tag="rate", stop=100)
            res = json.loads((OUT / "toy" / "CH_s1.json").read_text())
            digest("toy")
            arm = load("toy", "CH", 1)
            said = cl.say(arm, SAMPLE[:3])
            good = res["symbols"] == 65 and res["fresh"]["draw"]["n_outright"] > 0 and len(res["sample"]) == len(SAMPLE) \
                and (OUT / "toy" / "digest.txt").exists() and net_path("toy", "CA", 1).exists() \
                and said == res["sample"][:3] and arm.net.V == 65
        finally:
            OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS = keep
            TOY = None
            unpoint()
    tell("6. toy runs go end to end: practice, the four tests with drawings scored, the sample, the files, the digest, "
         "and a saved network opened again says what it said", good)
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "digest", "say"])
    ap.add_argument("lines", nargs="*")
    ap.add_argument("--set", default="pilot1")
    ap.add_argument("--arm", choices=ARMS, default="C")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--own", type=float, default=None, help="a clump's own rate (arms CA, CT, CM)")
    ap.add_argument("--numbers", type=int, default=1_000_000)
    ap.add_argument("--stretch", type=int, default=256)
    ap.add_argument("--updates", type=int, default=6000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if a.cmd == "check":
        sys.exit(0 if check("cpu") else 1)
    elif a.cmd == "run":
        t0 = time.strftime("%H:%M:%S")
        print(f"{t0} v1 set {a.set}: arm {a.arm}, seed {a.seed}, {a.numbers:,} numbers asked, stretch {a.stretch}, "
              f"{a.updates:,} updates, lr {a.lr}" + (f", clump's own {a.own}" if a.own else ""), flush=True)
        run(a.set, a.arm, a.seed, dev, a.lr, a.numbers, a.stretch, a.updates, a.own, a.tag, a.stop)
    elif a.cmd == "digest":
        digest(a.set)
    else:
        arm = load(a.set, a.arm, a.seed)
        for q, said in zip(a.lines, cl.say(arm, a.lines)):
            print(f"you:     {q}\ncircuit: {said}")
            if said and set(said) <= set(dw.STEPS):
                print("\n".join("           " + row for row in dw.sketch(said)))


if __name__ == "__main__":
    main()
