"""Builds pass_marks_v1_pilot6.txt. usage: python3 make_marks6.py PARTS.json OUT.txt
PARTS: syd, utc, base (3, 4 or 5), ref_set, ref (dict of the reference set's figures by name: lists of three),
counts (dict of the fixed test's counts), seen (list), expect (list), cost (list), checks (str)."""
import json
import pathlib
import sys
import textwrap

parts, out = json.loads(pathlib.Path(sys.argv[1]).read_text()), pathlib.Path(sys.argv[2])
base, ref, C = parts["base"], parts["ref"], parts["counts"]
three = lambda v: ", ".join(f"{x:.2f}" for x in v[:-1]) + f" and {v[-1]:.2f}"  # noqa: E731
mean = lambda v: sum(v) / len(v)  # noqa: E731


def para(text, first="", rest=""):
    return "\n".join(textwrap.wrap(text, 118, initial_indent=first, subsequent_indent=rest, break_long_words=False,
                                   break_on_hyphens=False))


BASE_WORDS = {3: "the picture said before it is drawn from memory",
              5: "the picture and a drawing's legs said first",
              4: "the picture and a drawing's legs said first, and paths"}[base]
SEE = {3: "A small left corner going right.", 4: "ru: a small left corner going right.",
       5: "ru: a small left corner going right."}[base]
HERE = {3: "Here is a big zigzag going up: 666666888888666666888888",
        4: "Here is a big zigzag going up: ruru: 666666888888666666888888",
        5: "Here is a big zigzag going up: ruru: 666666888888666666888888"}[base]
L = ["PASS MARKS FOR THE SIXTH PILOT: THE EYE, ITS OWN DRAWINGS AND CHOICES, AND QUESTIONS THAT NEED MORE THAN ONE FACT",
     para(f"Written by Claude (an AI assistant made by Anthropic) at {parts['syd']} Sydney time on 16 December 2026 "
          f"({parts['utc']} UTC on 15 December), before any run of set pilot6_w6_cfb. Scripts: desk_world6.py (the text: "
          f"desk_world{base}.py's with six new kinds of turn; selftest of ten items), desk_world2.py (the generator: one "
          "hook added, the texts of worlds 2 to 5 unchanged to the character on five readers and their reply tables), "
          "circuit_v1_long.py (picture world 6; selftest of eight items, the eighth with a set of world 6 run end to "
          f"end), circuit_v1_chat.py (five items), vast_v1_pilot6_16_dec.sh. {parts['checks']}"),
     "", "WHY",
     para("v1 and v1.1 answer about one thing at a time: one fact, one cup, one room, one count, one picture. They never "
          "look at a drawing, they do not know what they themselves have drawn, and they never choose. The owner's aim "
          "for the companion (14 December) is that it sees, draws with intent of its own, and holds a real back-and-forth "
          "conversation. This pilot asks whether the same small network can take six new kinds of turn toward that, in "
          "the same text, without paying for them with what it already does."),
     "", para(f"THE CHANGE (desk_world6.py: desk_world{base}.py's text, {BASE_WORDS}, with about one turn in seven of a "
              "new kind)"),
     "  see     steps are shown and it names them:",
     f"          Q: What is this: 666888?                 A: {SEE}",
     "  drew    what it last drew itself, whoever asked for it and however long ago:",
     "          Q: What did you draw?                    A: I drew a big left square going right.",
     "  choose  a picture of its own choosing, with nothing or one word given; it says its choice, then draws it:",
     f"          Q: Draw something.                       A: {HERE}",
     "  sum     everything told about the person, in the order told:",
     "          Q: What do you know about me?            A: Your dog's name is Rex and you live in Perth.",
     "  who     a room is asked about, not a person:",
     "          Q: Who is in the kitchen?                A: Ben is in the kitchen.",
     "  more    a count against a number said (and, rarely, against another count):",
     "          Q: Do I have more than three apples?     A: You have five apples, so yes.",
     para("Each has its empty reply (\"I have not drawn anything.\", \"I don't know anything about you.\", \"I don't "
          "know.\"). A new turn is one more turn of its session: the turns of the old kinds stay as many as they were going "
          "to be, so they are the base text's own with new turns set between them. A practice reader is never shown a "
          "held-back picture's or path's steps and never chooses a held-back picture; a test reader is and does."),
     para("A picture of its own choosing has no one right reply. In the test text the picture is one drawn at random from "
          "those that fit, and the turn is scored from after the picture said: given that picture, are the legs and the "
          "steps its own? Whether the network, typing by itself, says a picture that fits and how many different ones is "
          "a look after the run, not a mark."),
     para(f"The fixed test text of fresh sessions holds {C['n_new_kinds']:,} turns of the new kinds: {C['n_see']:,} of steps "
          f"shown ({C['n_see_new']} of held-back things, {C['n_see_path']} of paths), {C['n_choose']:,} choices "
          f"({C['n_choose_new']} of held-back pictures) and, counted with something to say, {C['n_drew']} of what it drew, "
          f"{C['n_sum']} of what it was told, {C['n_who']} of who is in a room, {C['n_more']} of a count against a number "
          f"and {C['n_more_two_known']} against another count. In {C['n_empty']} more turns of the last four kinds the "
          "right reply is the empty one. Counted with no network."),
     "", "WHAT RUNS",
     *[para(x) for x in parts["what_runs"]],
     "",
     para("THE MARKS (fresh sessions, from rest; every seed is seeds 1, 2 and 3; a mean is over the three; a new kind's "
          f"figure is of its turns with something to say; \"the reference\" is {parts['ref_set']})"),
     "  V0  The test is sound: questions about things told from rest and carried on agree within 10 points.",
     para("K1  NOTHING ELSE PAYS. Among the old kinds of turn: the five talk threads' mean is within 4 points of the "
          f"reference's ({mean(ref['talk5']):.2f}) or above; \"I don't know.\" is within 5 points of its mean "
          f"({mean(ref['not_told']):.2f}); practised pictures named are 95% or more on every seed; practised pictures from "
          f"memory are no more than 5 points below on the mean ({mean(ref['d_told_old']):.2f}); held-back pictures named "
          f"({mean(ref['d_outright_new']):.2f}) and from memory ({mean(ref['d_told_new']):.2f}) no more than 8 below.",
          "  ", "      "),
     para("E1  IT SEES. Steps shown are named right 60% of the time or more on every seed and 70% or more on the mean; "
          "held-back ones 40% or more on the mean.", "  ", "      "),
     para("E2  IT KNOWS WHAT IT DREW. \"What did you draw?\": 60% or more on the mean.", "  ", "      "),
     para("E3  IT DRAWS WHAT IT CHOSE. A picture of its own choosing, from after the picture said: 85% or more on the "
          "mean.", "  ", "      "),
     para("T1  SEVERAL FACTS AT ONCE. Everything told about the person: 50% or more on the mean.", "  ", "      "),
     para("T2  A THREAD READ BACKWARDS. Who is in a room: 60% or more on the mean.", "  ", "      "),
     para("T3  A COUNT COMPARED. A count against a number said: 45% or more on the mean.", "  ", "      "),
     para("Reported beside the marks, not marks: each kind's empty reply; shapes and paths shown apart; held-back things "
          "drawn and chosen; a count against another count (rare in the text); every thread; the drawings; sessions of "
          "30-48 turns; bits a character."),
     "",
     "THE RULE (written now)",
     para("V0 and K1 hold, and at least four of E1, E2, E3, T1, T2 and T3: desk_world6.py is the text I put to the owner "
          "for the next full-size run. That run is not started under this pilot: it would cost more than he has allowed "
          "so far.", "  ", "  "),
     para("V0 holds and K1 fails: the new turns cost too much as they are. The kinds whose marks held are kept for a "
          "split pilot (the picture's three kinds alone; the talk's three alone), with its own marks.", "  ", "  "),
     para("K1 holds and fewer than four of the six: the kinds that held are kept, and the look at the others says "
          "whether they need more practice, a larger network or a different form.", "  ", "  "),
     "  No revision of this pilot.",
     "", "WHAT I HAVE SEEN WHEN WRITING THIS"]
L += [para(p) for p in parts["seen"]]
L += ["", "WHAT I EXPECT (my chance that the line holds)"]
L += [para(p) if not p.startswith("  ") else para(p.strip(), "  ", "  ") for p in parts["expect"]]
L += ["", "COST"] + [para(p) for p in parts["cost"]]
text = "\n".join(L) + "\n"
assert all(len(ln) <= 118 for ln in text.split("\n")), [ln for ln in text.split("\n") if len(ln) > 118]
out.write_text(text)
print(f"{out}: {len(text.splitlines())} lines, {len(text)} characters")
