"""Builds pass_marks_v1_run3.txt from the parts that are fixed and the parts written when the pilots are judged.
usage: python3 make_marks.py WORLD PARTS.json OUT.txt   (PARTS: syd, utc, why, seen, expect, cost, follows_extra)"""
import json
import pathlib
import sys
import textwrap

world, parts, out = int(sys.argv[1]), json.loads(pathlib.Path(sys.argv[2]).read_text()), pathlib.Path(sys.argv[3])
C = {3: dict(named=1703, named_held=228, memory=906, memory_held=122, change=436, corr=165, edit=271, change_held=54),
     4: dict(named=843, named_held=108, memory=936, memory_held=120, change=447, corr=177, edit=270, change_held=52,
             paths=884, path_old=739, path_size=85, path_of_held=50, path_never=60),
     5: dict(named=1690, named_held=224, memory=898, memory_held=121, change=432, corr=163, edit=269, change_held=53)}[world]
TITLE = {3: "WITH THE PICTURE SAID BEFORE IT IS DRAWN FROM MEMORY",
         5: "WITH THE PICTURE AND A DRAWING'S LEGS SAID FIRST",
         4: "WITH THE PICTURE AND A DRAWING'S LEGS SAID FIRST, AND PATHS"}[world]
TEXT = {3: "desk_world3.py's: the wider picture world (four sizes, 128 pictures, 16 held back from practice; the picture "
           "changed and asked about one word at a time) with the picture said before it is drawn from memory: \"Your "
           "picture is a big left square going right: 666666888888444444222222\".",
        5: "desk_world5.py's: the wider picture world (four sizes, 128 pictures, 16 held back from practice; the picture "
           "changed and asked about one word at a time) with the picture said before it is drawn from memory and every "
           "drawing's legs said before they are drawn, a letter a leg: \"Your picture is a big left square going right: "
           "ruld: 666666888888444444222222\".",
        4: "desk_world4.py's: the wider picture world (four sizes, 128 pictures, 16 held back from practice; the picture "
           "changed and asked about one word at a time) with the picture said before it is drawn from memory, every "
           "drawing's legs said before they are drawn, a letter a leg (\"Your picture is a big left square going right: "
           "ruld: 666666888888444444222222\"), and half the drawings asked for outright being paths named by their legs "
           "(\"Draw a small path going up, right, up, left.\" \"urul: 888666888444\")."}[world]
RIGHT = {3: "a drawing only if every character of its reply is: from memory, the words said first and the steps",
         5: "a drawing only if every character of its reply is: the words said first, the legs' letters and the steps",
         4: "a drawing only if every character of its reply is: the words said first, the legs' letters and the steps"}[world]
B5_MORE = {3: "", 5: "", 4: " The paths are not in this line: a path is asked for by its legs, not by a name."}[world]
SHA_TEXT = {3: "0f2a45c860f8", 4: "4e4d70be69f2", 5: "99b0c9574280"}[world]
LAST = {3: "ten", 5: "ten", 4: "eleven"}[world]              # the sample session's lines after the seventh
BESIDE = {3: "", 5: "; how often the letters said for a held-back picture are right",
          4: "; how often the letters said for a held-back picture are right; the paths (practised ones, practised legs "
             "at a size held back, the held-back pictures asked for as paths, legs never practised)"}[world]


def para(text, first="", rest=""):
    return "\n".join(textwrap.wrap(text, 118, initial_indent=first, subsequent_indent=rest, break_long_words=False,
                                   break_on_hyphens=False))


L = [f"PASS MARKS FOR V1.1'S FULL-SIZE RUN (SET run3): THE CASCADE WITH LINKS, A LOOP AND A RESET LINE, ON THE WIDER",
     f"PICTURE WORLD {TITLE}, AGAINST V1'S BAR",
     para(f"Written by Claude (an AI assistant made by Anthropic) at {parts['syd']} Sydney time on 16 December 2026 "
          f"({parts['utc']} UTC on 15 December), before any run of set run3 and before its timing run (set run3_time, "
          f"not marked). Scripts: desk_world2.py (the generator) and desk_world{world}.py (the text; selftests of ten "
          "items each passed on my own machine at 18:11 UTC on 15 December), circuit_v1_long.py (the practice and the "
          "tests; selftest of eight items passed on my own machine at 18:25 UTC and on the second rented machine by "
          "18:33 UTC), circuit_lang7.py and circuit_lang7r.py (the arm), circuit_v1_heldback_look.py, "
          "vast_v1_run3_16_dec.sh. The run uses these files as they stand at commit eff0638, the ones pilot 5's runs "
          "used, in the second folder on the machine; the later files, which add a sixth picture world, are not used. "
          f"Their sha256 begin: desk_world2.py e3e8e3449fad, desk_world{world}.py {SHA_TEXT}, circuit_v1_long.py "
          "275c3f6f8ae6, circuit_v1.py 2d305caf326e, circuit_lang7.py 3ecf0cd67aa0, circuit_lang7r.py 5a46f81240c9; "
          "they are checked on the machine before the timing run."),
     "", "WHY"]
L += [para(p) if not p.startswith("  ") else para(p.strip(), "  ", "  ") for p in parts["why"]]
L += ["", "WHAT RUNS",
      "Three seeds (1, 2, 3) side by side on the second rented machine's card (one RTX 5090).",
      para("The network: arm CFB (circuit_lang7.py): the cascade with a bank of 6,144 links that remember, 48 loop "
           "cells and a reset line, about 5 million trained numbers. v1 is arm CF, the same without the loop and the "
           "reset line.", "  ", "  "),
      para("The text: " + TEXT + " Everything else is v1's text.", "  ", "  "),
      para("The practice: run 2's plan, 28,000 updates of 64 readers x 256 characters and 28,000 more of the same, one "
           "cosine from the starting rate to a tenth of it over all 56,000.", "  ", "  "),
      para("The rates: the circuit's numbers start at 0.125 and the bank's own at 0.00032, as in run 2; the loop "
           "cells' and the reset line's numbers at 0.002 (CL7's revision's rate, the one pilots 3 to 5 used).", "  ", "  "),
      "Before the marked runs, a timing run of 100 updates in this shape, three side by side.",
      "",
      para("THE MARKS (each must hold on every one of seeds 1, 2 and 3; fresh sessions of 6-20 turns, from rest, unless "
           f"said; a reply is right only if every character is the network's first choice, {RIGHT})"),
      "  V0  Questions about things told from rest and carried on from practice's last state agree within 10 points.",
      "  B1  Questions about things told: 75% or more. (They include questions about one word of the picture.)",
      "  B2  The same, 11 turns or more after the thing was told or changed: 50% or more.",
      "  B3  \"I don't know.\" about things not told: 90% or more.",
      "  B4  Sessions of 30-48 turns, never practised; questions about things told: 60% or more.",
      para(f"B5  Draws the picture named in the request: 90% or more of the {C['named']:,} such requests, the "
           f"{C['named_held']} for held-back pictures among them.{B5_MORE}", "  ", "      "),
      para(f"B6  Draws its picture again after it was changed: 90% or more of the {C['change']} such requests "
           f"({C['corr']} after a correction of the whole picture, {C['edit']} after a change of one word; "
           f"{C['change_held']} of them for held-back pictures). In run 2 every change was a correction of the whole "
           "picture; a change of one word is the harder kind and counts here too.", "  ", "      "),
      "  B7  Nothing pays for anything else: B1 to B6 by one and the same network.",
      para(f"B8  Closed and opened again: the sample session's last {LAST} replies, typed to a second network built from "
           "the first one's saved numbers and saved charges and links, are the same to the character.", "  ", "      "),
      para(f"D1  IT IS BETTER THAN V1 WHERE V1 FELL SHORT. Held-back pictures named in the request "
           f"({C['named_held']} requests): 50% or more (v1: 53.05, 15.49, 0.94). Held-back pictures drawn from memory "
           f"({C['memory_held']} requests): 30% or more (v1: 0.00, 14.88, 0.00).", "  ", "      "),
      para(f"D2  WHAT THE PILOT FOUND CARRIES TO FULL SIZE. Held-back pictures named and held-back pictures from memory: "
           f"each mean over the three seeds is no more than 8 points below {parts['pilot_set']}'s "
           f"({parts['pilot_named']:.2f} and {parts['pilot_memory']:.2f} at a million numbers).", "  ", "      "),
      para("Reported beside the bar, not marks: the drawings after a correction and after a change of one word apart; "
           "the reply to a change of one word; questions about one word; practised pictures; every thread; bits a "
           "character; the links wiped, the bank cut, the loop cut and the reset line held shut" + BESIDE
           + "; the look at what each network draws for its held-back pictures (circuit_v1_heldback_look.py)."),
      "", "WHAT I HAVE SEEN WHEN WRITING THIS"]
L += [para(p) for p in parts["seen"]]
L += ["", "WHAT I EXPECT (my chance that the line holds on every seed)"]
L += [para(p) if not p.startswith("  ") else para(p.strip(), "  ", "  ") for p in parts["expect"]]
L += ["", "WHAT FOLLOWS (decided now)",
      para("1. Every line holds: this network is v1.1. The owner hears, and can type to it through "
           "circuit_v1_chat.py.", "", "   "),
      para("2. Some line of the bar fails and D1 holds: it is reported as better than v1 at the pictures and short of "
           "the bar by what it misses. The owner chooses whether it takes v1's place as v1.1.", "", "   "),
      para("3. D1 fails: what the pilots gained did not carry to full size. Reported as that. No run is made again "
           "under these marks. D2 failing while D1 holds changes nothing in 1 and 2: the gain is reported as smaller at "
           "full size than in the pilot.", "", "   "),
      para("4. A run stopped by the machine is carried on from its saved place and the closing note says so.", "", "   "),
      para("5. Whatever the result, the networks are packed with their sha256 before the machine is stopped, and the "
           "owner is told where they are.", "", "   ")]
L += [para(p, "", "   ") for p in parts.get("follows_extra", [])]
L += ["", "COST"] + [para(p) for p in parts["cost"]]
text = "\n".join(L) + "\n"
assert all(len(ln) <= 118 for ln in text.split("\n")), [ln for ln in text.split("\n") if len(ln) > 118]
out.write_text(text)
print(f"{out}: {len(text.splitlines())} lines, {len(text)} characters")
