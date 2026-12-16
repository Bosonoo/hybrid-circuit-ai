"""Type to v1 and watch it draw (15 December 2026). Written by Claude (an AI assistant made by Anthropic).

circuit_chat.py for a network of circuit_v1.py or circuit_v1_long.py: one that has read desk_world.py's text (or, for a
set of picture world 2, desk_world2.py's), so it talks as the others do and also draws. A line typed is read one character a beat; the reply is the circuit's own
first choice of character, beat after beat, until it ends the line itself. When the reply is pen steps (6 right,
8 up, 4 left, 2 down) the line they make is shown under it.

Its charges are saved after every turn beside the network, and the next chat carries on from them.
Inside its small world a reply is right or wrong and this script says which (desk_world.reread works the right
reply out from the lines typed, with no network).

usage (from lane_bench/):
  python -I -B -u circuit_v1_chat.py --set run1 --arm CH --seed 1            a finished run, from its saved charges
  python -I -B -u circuit_v1_chat.py --set run1 --arm CH --seed 1 --place    a run still practising: its last saved place
  python -I -B -u circuit_v1_chat.py --set run1 --rest                       start from rest and forget the saved charges
  python -I -B -u circuit_v1_chat.py say "My picture is a big zigzag going up." "Draw my picture."
  python -I -B -u circuit_v1_chat.py sheet [--set run3]                      what it was taught to understand
  python -I -B -u circuit_v1_chat.py check                                   selftest (a toy network made here)
While chatting: /new starts a new session, /rest puts every cell back to rest, /sheet, /help, /quit.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_chat as cc  # noqa: E402
import circuit_lang as cl  # noqa: E402
import circuit_lang3 as c3  # noqa: E402
import circuit_v1 as v1  # noqa: E402
import circuit_v1_long as vl  # noqa: E402
import desk_world as dw  # noqa: E402

SHEET = cc.SHEET.replace("(talk_world.py)", "(desk_world.py: talk_world.py's sentences and a picture)") + """
  Pictures     My picture is a small zigzag going left.   I want a big left square going up.
               sizes: small big     ways: right up left down
               shapes: line, left corner, right corner, left hook, right hook, left square, right square, zigzag
    change     No, my picture is a big line going down.   Actually, I want a small left hook going right.
    ask        What is my picture?   Which picture do I want?
    draw       Draw my picture.                                        (the picture it was told, from memory)
               Draw a small right hook going down.   Please draw a big zigzag going up.     (named in the request)
A drawing is a reply made of pen steps, one a beat: 6 right, 8 up, 4 left, 2 down. This script shows the line.
Eight of the 64 pictures were never shown in practice: """ + "; ".join(dw.words(p) for p in sorted(dw.HELD)) + ".\n"
SHEET2 = cc.SHEET.replace("(talk_world.py)", "(desk_world2.py: talk_world.py's sentences and a picture)") + """
  Pictures     My picture is a small zigzag going left.   I want a big left square going up.
               sizes: tiny small medium big     ways: right up left down
               shapes: line, left corner, right corner, left hook, right hook, left square, right square, zigzag
    change     No, my picture is a big line going down.   Actually, I want a small left hook going right.
    one word   Make it big.   Make it a zigzag.   Make it go left.          (it says the whole picture as it now is)
               Make my picture tiny.   Make my picture a line.   Make my picture go up.
    ask        What is my picture?   Which picture do I want?
               How big is my picture?   What shape is my picture?   Which way does my picture go?
    draw       Draw my picture.                                        (the picture it was told, from memory)
               Draw a medium right hook going down.   Please draw a big zigzag going up.    (named in the request)
A drawing is a reply made of pen steps, one a beat: 6 right, 8 up, 4 left, 2 down. This script shows the line.
Sixteen of the 128 pictures were never shown in practice: """ + "; ".join(vl.dw2.words(p) for p in sorted(vl.dw2.HELD)) + ".\n"


SHEET3 = SHEET2.replace("(desk_world2.py:", "(desk_world3.py:").replace(
    "    draw       Draw my picture.                                        (the picture it was told, from memory)",
    "    draw       Draw my picture.              (from memory: it says the picture, then draws it on the same line)")


SHEET5 = SHEET3.replace("(desk_world3.py:", "(desk_world5.py:").replace(
    "A drawing is a reply made of pen steps, one a beat: 6 right, 8 up, 4 left, 2 down. This script shows the line.",
    "A drawing says its legs first, a letter a leg (r right, u up, l left, d down), then a colon and the pen steps,\n"
    "one a beat: 6 right, 8 up, 4 left, 2 down (\"ruld: 666888444222\"). This script shows the line the steps make.")
SHEET4 = SHEET5.replace("(desk_world5.py:", "(desk_world4.py:").replace(
    "Please draw a big zigzag going up.    (named in the request)",
    "Please draw a big zigzag going up.    (named in the request)\n"
    "    a path     Draw a small path going up, right, up, left.   Please draw a big path going down, left.\n"
    "               (one to five legs, each a quarter turn from the one before; no leg goes straight on or back)")


SHEET6 = {"desk_world3": SHEET3, "desk_world4": SHEET4, "desk_world5": SHEET5}[vl.dw6.BASE_MODULE].replace(
    f"({vl.dw6.BASE_MODULE}.py:", "(desk_world6.py:") + """New in this text (desk_world6.py), each worked out from the session so far:
  show steps   What is this: 666888?   Look at this: 444222. What is it?        (it names the shape, or the path)
  its drawing  What did you draw?   What was your last drawing?
  about you    What do you know about me?   Tell me what you know about me.       (everything told about you)
  a room       Who is in the kitchen?   Who is there in the garden?
  counts       Do I have more than three apples?   Have I got more apples than books?
  its choice   Draw something.   Draw anything you like.   Draw something big.   Draw a zigzag.   Draw something
               going up.            (it says what it has chosen, then draws it; no one reply is the right one)
"""


SHEET9 = {"desk_world3": SHEET3, "desk_world4": SHEET4, "desk_world5": SHEET5}[vl.dw6.BASE_MODULE].replace(
    f"({vl.dw6.BASE_MODULE}.py:", "(desk_world9.py:") + """New in this text (desk_world9.py): a drawing is clean, a real thing is rough (some legs have a bump: a step to one
side, a step on, a step back; nothing tiny is real).
  show steps   What is this: 666888?   Look at this: 68626888. What is it?     (it names it; a real thing it calls real)
  its drawing  Draw this: 68626888.   Make a drawing of this: 666888.            (it says the legs, then draws them clean)
"""


def sheet():
    """What the set's network was taught to understand: by its picture world."""
    return {1: SHEET, 2: SHEET2, 3: SHEET3, 4: SHEET4, 5: SHEET5, 6: SHEET6, 7: SHEET6, 8: SHEET6,   # 7, 8: parts of 6's
            9: SHEET9, 10: SHEET9.replace("desk_world9.py", "desk_world10.py")}[vl.WORLD]   # 10: world 9's kinds, half as often


def chat_file(set_, name, seed, place):
    return c3.NETS / f"chat_v1_{set_}_{name}_s{seed}{'_place' if place else ''}.pt"


def open_arm(set_, name, seed, place=False):
    """The network, with the other scripts pointed at its picture world's text, and a line saying what it is."""
    vl.use_world(vl.world_of(set_))
    if place:
        ck = torch.load(vl.place_path(set_, name, seed), map_location="cpu", weights_only=False)
        v1.point(ck["numbers"], 256)
        arm = vl.make_arm(name, seed, "cpu", target=ck["numbers"])
        arm.net.load_state_dict(ck["net"])
        told = [r["told"] for r in ck["log"] if "told" in r]
        what = (f"its place saved at update {ck['update']:,} of {sum(p[0] for p in ck['plan']):,}"
                + (f"; on a small look it then got {told[-1]}% of questions about things told right" if told else ""))
    else:
        arm = vl.load(set_, name, seed)
        r = json.loads((v1.OUT / set_ / f"{name}_s{seed}.json").read_text())
        what = (f"in its test it got {r['fresh']['told']}% of questions about things told right, drew "
                f"{r['fresh']['draw']['outright']}% of pictures named in the request and {r['fresh']['draw']['told']}% of "
                f"\"Draw my picture.\" right, every character and every pen step its first choice")
    arm.net.eval()
    cc.tw = vl.dw                                            # circuit_chat's Chat now reads and rereads that world's text
    return arm, f"v1 set {set_}, arm {name}, seed {seed} ({arm.numbers:,} trained numbers): {what}."


def show(reply, want):
    print(f"circuit: {reply}\n         {cc.verdict(reply, want)}")
    steps, right = vl.pen_steps(reply), vl.pen_steps(want or "")
    if steps:
        print("\n".join("           " + row for row in dw.sketch(steps)))
        if want != reply and right and right != steps:
            print("         the right drawing:\n" + "\n".join("           " + row for row in dw.sketch(right)))


def talk(set_, name, seed, place, rest, lines=None):
    arm, what = open_arm(set_, name, seed, place)
    chat = cc.Chat(arm, chat_file(set_, name, seed, place), rest=rest)
    print(what)
    if chat.saved and not rest:
        print(f"Carrying on from the charges saved at {chat.saved}: {chat.read:,} characters read so far, "
              f"{len(chat.turns)} turns into its session.")
        for q, a in chat.turns[-6:]:
            print(f"   earlier  you: {q}\n            circuit: {a}")
    else:
        print("Starting from rest: it has read nothing yet.")
    if lines is not None:
        for line in lines:
            if cc.strange(line):
                print(f"you:     {line}\n         not typed to it: it has no signal for {' '.join(map(repr, cc.strange(line)))}")
                continue
            print(f"you:     {line}")
            show(*chat.say(line))
        return
    print("It only knows a small world of sentences; /sheet shows them. /help lists the commands. /quit leaves.\n")
    while True:
        try:
            line = input("you:     ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/q", "/exit"):
            break
        if line == "/help":
            print(cc.HELP)
        elif line == "/sheet":
            print(sheet())
        elif line == "/new":
            chat.new()
            print("         (a new session: by what it was taught, nothing told before this holds)")
        elif line == "/rest":
            chat.rest()
            print("         (every cell is back at rest)")
        elif line.startswith("/"):
            print("         (not a command; /help lists them)")
        elif cc.strange(line):
            print(f"         (not typed to it: it has no signal for {' '.join(map(repr, cc.strange(line)))}; numbers go in "
                  "words)")
        else:
            show(*chat.say(line))
    print(f"Its charges are saved ({chat.read:,} characters read). The next chat carries on from here.")


def check():
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    keep = (v1.OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS, cc.tw)
    with tempfile.TemporaryDirectory() as tmp:
        v1.OUT, c3.NETS = Path(tmp) / "res", Path(tmp) / "nets"
        cl.TEST_B, cl.TEST_CHARS = 8, 3000
        try:
            vl.run("toy", "CH", 1, "cpu", 0.125, 60_000, vl.parse_plan("100x8x64,100x2x256"))
            r = json.loads((v1.OUT / "toy" / "CH_s1.json").read_text())
            arm, what = open_arm("toy", "CH", 1)
            chat = cc.Chat(arm, chat_file("toy", "CH", 1, False), rest=True)
            got = [chat.say(q) for q in v1.SAMPLE[:6]]
            same = [g[0] for g in got] == r["sample"][:6]
            wants = [g[1] for g in got] == v1.SAMPLE_WANT[:6]
            again = cc.Chat(arm, chat_file("toy", "CH", 1, False))          # opened again: carries on from the file
            rest_ = [again.say(q)[0] for q in v1.SAMPLE[6:9]]
            carried = rest_ == r["sample"][6:9] and again.read > chat.read and len(again.turns) == 9
            v1.unpoint()
            arm2, what2 = open_arm("toy", "CH", 1, place=True)
            first = cc.Chat(arm2, None).say(v1.SAMPLE[0])[0]
            placed = first == r["sample"][0] and "update 200 of 200" in what2
            typed = cc.strange("Please draw a big zigzag going up.") == [] and cc.strange("Draw 5 lines.") == ["5"]
            v1.unpoint()
            vl.set_world("toy2", 2)
            vl.use_world(2)
            vl.run("toy2", "CH", 1, "cpu", 0.125, 60_000, vl.parse_plan("100x8x64,100x2x256"))
            r2 = json.loads((v1.OUT / "toy2" / "CH_s1.json").read_text())
            v1.unpoint()
            vl.use_world(1)                                  # open_arm finds the set's world by itself
            armw, whatw = open_arm("toy2", "CH", 1)
            chatw = cc.Chat(armw, chat_file("toy2", "CH", 1, False), rest=True)
            gotw = [chatw.say(q) for q in vl.SAMPLE2]
            wide = vl.WORLD == 2 and [g[0] for g in gotw] == r2["sample"] and [g[1] for g in gotw] == vl.SAMPLE2_WANT \
                and "Make it big." in sheet() and "Sixteen of the 128" in sheet() and cc.strange("Make it go left.") == []
            v1.unpoint()
            vl.use_world(1)
            arm3, _ = open_arm("toy", "CH", 1)               # and a set of world 1 opens as before, after one of world 2
            back = vl.WORLD == 1 and cc.Chat(arm3, None).say(v1.SAMPLE[0])[0] == r["sample"][0] and sheet() == SHEET
            v1.unpoint()
            vl.use_world(3)                                  # world 3: the right reply to "Draw my picture." says the picture first
            wants3 = [w for _, w in vl.dw.reread("Q: My picture is a big line going up.\nA: x\nQ: Draw my picture.\nA: x\n")]
            third = SHEET3 != SHEET2 and sheet() == SHEET3 and "it says the picture, then draws it" in SHEET3 \
                and wants3[1] == "Your picture is a big line going up: 888888" and vl.pen_steps(wants3[1]) == "888888"
            vl.use_world(4)                                  # world 4: legs first, and paths
            wants4 = [w for _, w in vl.dw.reread("Q: My picture is a big line going up.\nA: x\nQ: Draw my picture.\nA: x\n"
                                                 "Q: Draw a tiny path going left, down, left.\nA: x\n")]
            third = third and sheet() == SHEET4 and "a path     Draw a small path going up, right, up, left." in SHEET4 \
                and "ruld: 666888444222" in SHEET4 and "a path" not in SHEET5 and "ruld: 666888444222" in SHEET5 \
                and wants4[1:] == ["Your picture is a big line going up: u: 888888", "ldl: 442244"] \
                and [vl.pen_steps(w) for w in wants4[1:]] == ["888888", "442244"] \
                and cc.strange("Draw a tiny path going left, down, left.") == []
            vl.use_world(6)                                  # world 6: five new kinds of turn
            wants6 = [w for _, w in vl.dw.reread("Q: Draw a tiny path going left, down, left.\nA: x\nQ: What did you draw?\nA: x\n"
                                                 "Q: What is this: 442244?\nA: x\nQ: Who is in the hall?\nA: x\n")]
            third = third and sheet() == SHEET6 and "What did you draw?" in SHEET6 and SHEET6.startswith(SHEET4[:20]) \
                and wants6[1:] == ["I drew a tiny path going left, down, left.", "ldl: a tiny path going left, down, left.",
                                   "I don't know."] and cc.strange("Look at this: 442244. What is it?") == []
            vl.use_world(1)
        finally:
            v1.OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS, cc.tw = keep
            v1.unpoint()
            vl.use_world(1)
    tell("1. typed through this script a toy network says what its test's sample session says, and the right replies "
         "(a drawing among them) are worked out without it", same and wants, what[:60])
    tell("2. closed and opened again from its file it carries on mid-session and still says the same", carried)
    tell("3. a run's saved place opens too", placed)
    rows = dw.sketch("666888444222")
    tell("4. pen steps are shown as the line they make, the sheet names the pictures, and a character it has no signal for "
         "is not typed to it", len(rows) >= 3 and "zigzag" in SHEET and "Draw my picture." in SHEET and typed)
    tell("5. a set of picture world 2 opens with its own world: the replies to changes of one word and to questions about "
         "one word are worked out without the network, its sample session is said as its test said it, the sheet is "
         "that world's, and a set of world 1 opens as before afterwards; world 3's sheet and right replies say the "
         "picture before the drawing from memory; world 4's say the legs before the steps and have paths; world 6's "
         "have its six new kinds of turn", wide and back and third)
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chat", choices=["chat", "say", "sheet", "check"])
    ap.add_argument("lines", nargs="*")
    ap.add_argument("--set", default="run1")
    ap.add_argument("--arm", default="CH")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--place", action="store_true", help="a run still practising: type to its last saved place")
    ap.add_argument("--rest", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    vl.use_world(vl.world_of(a.set))
    if a.cmd == "sheet":
        print(sheet())
        return
    have = vl.place_path(a.set, a.arm, a.seed) if a.place else v1.net_path(a.set, a.arm, a.seed)
    if not have.exists():
        sys.exit(f"nothing at {have}: it is made by that run, on the machine that ran it")
    talk(a.set, a.arm, a.seed, a.place, a.rest, a.lines if a.cmd == "say" else None)


if __name__ == "__main__":
    main()
