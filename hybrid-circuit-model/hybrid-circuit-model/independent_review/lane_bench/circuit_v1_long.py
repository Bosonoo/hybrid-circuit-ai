"""v1's long practice: the text written as it is read, in stages, with its place saved (15 December 2026).
Written by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v1_run1.txt.

circuit_v1.py's runs are circuit_lang3.practice as it stands: the whole practice text is written before the first
update, the stretch is one length from start to end, and a run that is stopped is lost. A run several times as long,
at five times the size, can afford none of the three. This script is the same practice (Adam, a cosine from the
starting rate to a tenth of it over the whole run, gradients clipped at 1, the state carried from update to update,
readers put to rest now and then, the memory cells' switches trimmed every fifth update) with three changes:

  1. The text is written as it is needed. A reader still reads a run of pieces, each piece its own desk_world reader
     read from the start of a session, each lasting a whole number of updates drawn with the same chance of ending.
  2. A run is a list of stages, each with its own readers and stretch ("12000x64x256,12000x16x1024": 12,000 updates
     of 64 readers x 256 characters, then 12,000 of 16 x 1,024). One cosine runs over all of it. At a new stage
     every reader starts a new session at rest. The stages after the first take their readers and stretch from
     results/circuit_v1/<set>/next_stage.txt (one line, say "16x1024") if that file is there when the stage starts:
     this is how a result that comes in while a run is going can decide the run's later stages by a rule written
     down before the run.
  3. Every 500 updates the run saves its place (the network, Adam's moments, the readers' states, where each reader
     is in its text). Started again with the same arguments it carries on from there; on a processor the numbers
     it ends with are the same to the last bit (selftest 4).

After practice a run is tested as circuit_v1.py tests one (fresh and long sessions, from rest and carried on, the
drawings scored, the sample session), its files are written where circuit_v1.py's go, so circuit_v1.py's `say` and
circuit_v1.load open it, and one test is added: the sample session typed in one go, and typed with the network and
its charges saved to files part way and opened again from the files. The same replies, to the character?

usage (from lane_bench/):
  python -I -B -u circuit_v1_long.py check
  python -I -B -u circuit_v1_long.py run --set run1 --arm CH --seed 1 --lr 0.125 --numbers 5000000 --plan 12000x64x256,12000x16x1024
  python -I -B -u circuit_v1_long.py run ... --tag time --stop 100           (a timing or rate run: no place saved, no tests)
  python -I -B -u circuit_v1_long.py rates --set run1 --arm CH --numbers 5000000 --plan ... --lrs 0.05,0.125,0.3125
  python -I -B -u circuit_v1_long.py all --set run1 --arm CH --lr 0.125 --numbers 5000000 --plan ... [--seeds 1,2,3]
  python -I -B -u circuit_v1_long.py digest --set run1
  python -I -B -u circuit_v1_long.py peek --set run1 --arm CH --seeds 1,2,3 [--cpu]     (runs still practising, tested as they stand)
  python -I -B -u circuit_v1_long.py say --set run1 --arm CH --seed 1 [--place] "My picture is a big line going up." "Draw my picture."

THE PICTURE WORLD (16 December 2026). A set of runs practises and is tested on one text. Sets made before that day
are of picture world 1, desk_world.py. A new set can be started with --world 2 for desk_world2.py's text: four
sizes of picture, the picture changed and asked about one word at a time (pass_marks_v1_pilot2.txt). The set's
folder then holds world.txt and every later command for the set uses that world by itself; the drawings are
scored with that world's added kinds of turn, and its own sample session is typed.
  python -I -B -u circuit_v1_long.py all --set pilot2_w2 --arm CF --lr 0.125 --own 0.00032 --numbers 1000000 --plan 6000x64x256 --world 2
Picture world 3 is desk_world3.py: world 2 with the picture said before it is drawn from memory
(pass_marks_v1_pilot4.txt). Its drawings from memory are scored whole: the words and the steps.
Picture worlds 4 and 5 (desk_world4.py, desk_world5.py; pass_marks_v1_pilot5.txt) are world 3 with a drawing's legs
said before they are drawn ("ruld: 666666888888444444222222"); in world 4 half the drawings asked for outright are
of a path named by its legs, scored apart from the drawings of a named shape.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang as cl  # noqa: E402
import circuit_lang3 as c3  # noqa: E402
import circuit_lang6 as c6  # noqa: E402
import circuit_lang7 as c7  # noqa: E402
import circuit_lang7r as c7r  # noqa: E402
import circuit_v1 as v1  # noqa: E402
import desk_world as dw  # noqa: E402
import desk_world2 as dw2  # noqa: E402
import desk_world3 as dw3  # noqa: E402
import desk_world4 as dw4  # noqa: E402
import desk_world5 as dw5  # noqa: E402
import desk_world6 as dw6  # noqa: E402
import desk_world7 as dw7  # noqa: E402
import desk_world8 as dw8  # noqa: E402
import desk_world9 as dw9  # noqa: E402
import desk_world10 as dw10  # noqa: E402

MARKS = "pass_marks_v1_run1.txt"
MARKS_OF = dict(run2="pass_marks_v1_run2.txt", run3="pass_marks_v1_run3.txt")   # a set's own pass marks, if not run 1's


def marks_of(set_):
    return f"pass_marks_v1_{set_[:6]}.txt" if set_.startswith(tuple(f"pilot{k}_" for k in range(2, 10))) else MARKS_OF.get(set_)


BANKED = c6.ARMS + c7.ARMS                                   # the arms with a bank of links: circuit_lang6's two, circuit_lang7's three
ARMS = c3.ARMS + BANKED                                      # circuit_lang3's arms, and those
P_256 = 1.0 / 32                                             # a reader's chance of being put to rest after 256 characters (CL3's)
LANE, CAL_LANE = 100, 990                                    # stage k's readers are numbered from k * LANE; start_up's from CAL_LANE
SAVE_EVERY, LOOK_EVERY = 500, 500
PILOT_SEED, PILOT_STOP = c3.PILOT_SEED, c3.PILOT_STOP
HALF = 7                                                     # the sample session is closed and opened again after this many lines
LN2 = math.log(2.0)
BAR = dict(told=75.0, late=50.0, untold=90.0, long=60.0, drawn=90.0, redrawn=90.0, v0=10.0)   # V1_SPEC.md's bar

# ------------------------------------------------------------------------------------ the picture world in use
# A set of runs practises and is tested on one picture world: 1 is desk_world.py (runs 1 and 2), 2 is desk_world2.py
# (four sizes, the picture changed and asked about one word at a time), 3 is desk_world3.py (world 2 with the
# picture said before it is drawn from memory), 5 is desk_world5.py (world 3 with a drawing's legs said before they
# are drawn), 4 is desk_world4.py (world 5 with paths: drawings asked for by their legs), 6 is desk_world6.py (one
# of worlds 3 to 5, the one it names, with six new kinds of turn: steps shown and named, what the companion last drew, everything told about the
# person, who is in a room, a count compared, a picture of its own choosing), 7 and 8 are world 6 with the picture's
# three new kinds alone (desk_world7.py: see, drew, choose) and the talk's three alone (desk_world8.py: sum, who,
# more), 9 is desk_world9.py (the base world with things shown, clean and real, and its own drawing of a thing
# shown), 10 is desk_world10.py (world 9 with half as many of those turns: one turn in twenty, and nothing else
# changed; it is scored and its sample session typed as world 9's). A set of a world other than 1 has
# world.txt in its results folder, written when its first run is launched; every later command for the set reads it.
WORLD = 1
_WORLD1 = dict(dw=dw, drawings=v1.drawings, sample=(v1.SAMPLE, v1.SAMPLE_WANT))
SAMPLE2 = ["Hello.", "My dog's name is Rex.", "My picture is a small left square going right.",
           "The ball is under the left cup.", "What is my dog's name?", "Draw my picture.", "Make it big.",
           "I swap the left cup and the right cup.", "Draw my picture.", "Make it go up.", "Which way does my picture go?",
           "Where is the ball?", "No, my picture is a tiny zigzag going down.", "What is my picture?", "Draw my picture.",
           "Draw a medium right hook going left.", "Where do I live?"]
SAMPLE2_WANT = [w for _, w in dw2.reread("".join(f"Q: {q}\nA: x\n" for q in SAMPLE2))]
SAMPLE3_WANT = [w for _, w in dw3.reread("".join(f"Q: {q}\nA: x\n" for q in SAMPLE2))]
SAMPLE4 = SAMPLE2[:-1] + ["Draw a small path going up, right, up, left.", SAMPLE2[-1]]   # world 4's: one path among them
SAMPLE4_WANT = [w for _, w in dw4.reread("".join(f"Q: {q}\nA: x\n" for q in SAMPLE4))]
SAMPLE5_WANT = [w for _, w in dw5.reread("".join(f"Q: {q}\nA: x\n" for q in SAMPLE2))]
BASE6 = int(dw6.BASE_MODULE[-1])                             # the picture world desk_world6.py is built on
_SAMPLE_OF = {3: SAMPLE2, 4: SAMPLE4, 5: SAMPLE2}             # the sample session of each world a text can be built on
SAMPLE6 = _SAMPLE_OF[BASE6][:-1] + ["What did you draw?", "What is this: 666888?", "My favourite colour is red.",
                                    "What do you know about me?", "Ben is in the kitchen.", "Who is in the kitchen?",
                                    "I have five apples.", "Do I have more than three apples?",
                                    _SAMPLE_OF[BASE6][-1]]   # world 6's: its base's, and its new kinds (none of its own choosing)
SAMPLE6_WANT = [w for _, w in dw6.reread("".join(f"Q: {q}\nA: x\n" for q in SAMPLE6))]
SAMPLE7 = SAMPLE6[:-7] + SAMPLE6[-1:]                        # world 7's: the base's, and the picture's new kinds
SAMPLE8 = SAMPLE6[:-9] + SAMPLE6[-7:]                        # world 8's: the base's, and the talk's new kinds
SAMPLE9 = _SAMPLE_OF[BASE6][:-1] + ["What is this: 666888?", "What is this: 68626888?", "Draw this: 68626888.",
                                    _SAMPLE_OF[BASE6][-1]]   # world 9's: a drawing shown, a real thing shown, its own drawing
SAMPLE7_WANT = [w for _, w in dw7.reread("".join(f"Q: {q}\nA: x\n" for q in SAMPLE7))]
SAMPLE9_WANT = [w for _, w in dw9.reread("".join(f"Q: {q}\nA: x\n" for q in SAMPLE9))]
SAMPLE8_WANT = [w for _, w in dw8.reread("".join(f"Q: {q}\nA: x\n" for q in SAMPLE8))]
SAMPLE10_WANT = [w for _, w in dw10.reread("".join(f"Q: {q}\nA: x\n" for q in SAMPLE9))]   # world 10's session is world 9's
WORLDS = {1: "desk_world.py", 2: "desk_world2.py", 3: "desk_world3.py", 4: "desk_world4.py", 5: "desk_world5.py",
          6: "desk_world6.py", 7: "desk_world7.py", 8: "desk_world8.py", 9: "desk_world9.py", 10: "desk_world10.py"}
REAL_WORLDS = (9, 10)                                        # the worlds with real things: desk_world9.py and its half share
_WIDE = {2: (dw2, SAMPLE2, SAMPLE2_WANT), 3: (dw3, SAMPLE2, SAMPLE3_WANT), 4: (dw4, SAMPLE4, SAMPLE4_WANT),
         5: (dw5, SAMPLE2, SAMPLE5_WANT), 6: (dw6, SAMPLE6, SAMPLE6_WANT), 7: (dw7, SAMPLE7, SAMPLE7_WANT),
         8: (dw8, SAMPLE8, SAMPLE8_WANT), 9: (dw9, SAMPLE9, SAMPLE9_WANT), 10: (dw10, SAMPLE9, SAMPLE10_WANT)}


def pen_steps(reply):
    """The pen steps in a reply: all of it if it is a drawing, what follows its last ": " if the picture or the
    legs are said first (picture worlds 3 to 5), nothing if it is not a drawing."""
    tail = reply.rsplit(": ", 1)[-1] if reply else ""
    return tail if tail and set(tail) <= set(dw.STEPS) else ""


def drawings2(rows):
    """circuit_v1.drawings for desk_world2's rows, which have one more column (the flags), with what that world
    adds: the picture drawn again after a change of the whole picture and after a change of one word; questions
    about one word of it; and the reply to a change, which says the whole picture (apart: the changes that make a
    held-back picture, which practice never shows being made)."""
    out = _WORLD1["drawings"](rows)
    pic, known, new = rows[:, 2] == v1.PIC, rows[:, 4] == 1, rows[:, 8] == 1
    edited, one = (rows[:, 9] & dw2.EDITED) > 0, (rows[:, 9] & dw2.ONE_WORD) > 0
    told = (rows[:, 3] == v1.DRAW) & pic
    asked = (rows[:, 3] == dw2.TURNS.index("ask")) & pic & known
    change = (rows[:, 3] == dw2.TURNS.index("change")) & pic
    held = (rows[:, 9] & dw2.TO_HELD) > 0
    out.update(told_after_correction=cl.pct(rows, told & (rows[:, 5] > 0) & ~edited), told_after_edit=cl.pct(rows, told & edited),
               n_after_correction=int((told & (rows[:, 5] > 0) & ~edited).sum()), n_after_edit=int((told & edited).sum()),
               told_after_edit_old=cl.pct(rows, told & edited & ~new), told_after_edit_new=cl.pct(rows, told & edited & new),
               one_word=cl.pct(rows, asked & one), whole_words=cl.pct(rows, asked & ~one), n_one_word=int((asked & one).sum()),
               one_word_after_edit=cl.pct(rows, asked & one & edited),
               says_edit=cl.pct(rows, change & edited), says_correction=cl.pct(rows, change & ~edited),
               n_says_edit=int((change & edited).sum()), says_edit_new=cl.pct(rows, change & edited & held),
               n_says_edit_new=int((change & edited & held).sum()), says_edit_old=cl.pct(rows, change & edited & ~held))
    path = (rows[:, 9] & dw2.PATH) > 0
    if path.any():                                           # world 4: 'outright' stays the requests that name a shape
        named = (rows[:, 3] == v1.DRAW) & (rows[:, 2] == v1.OUTRIGHT) & ~path
        never, of_held = (rows[:, 9] & dw2.PATH_NEVER) > 0, (rows[:, 9] & dw2.PATH_OF_HELD) > 0
        out.update(outright=cl.pct(rows, named), n_outright=int(named.sum()), outright_old=cl.pct(rows, named & ~new),
                   outright_new=cl.pct(rows, named & new), n_outright_new=int((named & new).sum()),
                   path=cl.pct(rows, path), n_path=int(path.sum()), path_old=cl.pct(rows, path & ~new),
                   path_new_size=cl.pct(rows, path & new & ~never), n_path_new_size=int((path & new & ~never).sum()),
                   path_of_held=cl.pct(rows, path & of_held), n_path_of_held=int((path & of_held).sum()),
                   path_never=cl.pct(rows, path & never), n_path_never=int((path & never).sum()))
    return out


def drawings6(rows):
    """drawings2 for desk_world6's rows, with its six new kinds of turn, each scored apart from every older kind:
    'see' steps shown and named (held-back ones apart; shapes and paths apart); 'drew' what the companion last drew;
    'sum' everything told about the person; 'who' who is in a room; 'more' a count against a number said, and
    ('more_two') against another count; 'choose' a picture of its own choosing, scored from after the picture it
    is made to say: are the legs and steps that picture's (held-back pictures apart). A kind's own figure is of
    its turns with something to say; '_none' is of its turns whose right reply is the empty one."""
    out = drawings2(rows)
    see, drew, sm, who, more, choose = (rows[:, 3] == dw6.TURNS.index(k) for k in dw6.NEW)
    known, new = rows[:, 4] == 1, rows[:, 8] == 1
    path, two = (rows[:, 9] & dw6.SEE_PATH) > 0, (rows[:, 9] & dw6.TWO) > 0
    out.update(see=cl.pct(rows, see), n_see=int(see.sum()), see_old=cl.pct(rows, see & ~new), see_new=cl.pct(rows, see & new),
               n_see_new=int((see & new).sum()), see_shape=cl.pct(rows, see & ~path), see_path=cl.pct(rows, see & path),
               n_see_path=int((see & path).sum()),
               drew=cl.pct(rows, drew & known), n_drew=int((drew & known).sum()), drew_new=cl.pct(rows, drew & known & new),
               n_drew_new=int((drew & known & new).sum()), drew_none=cl.pct(rows, drew & ~known),
               sum=cl.pct(rows, sm & known), n_sum=int((sm & known).sum()), sum_none=cl.pct(rows, sm & ~known),
               who=cl.pct(rows, who & known), n_who=int((who & known).sum()), who_none=cl.pct(rows, who & ~known),
               more=cl.pct(rows, more & known & ~two), n_more=int((more & known & ~two).sum()),
               more_two=cl.pct(rows, more & two), n_more_two=int((more & two).sum()), more_none=cl.pct(rows, more & ~known),
               choose=cl.pct(rows, choose), n_choose=int(choose.sum()), choose_new=cl.pct(rows, choose & new),
               n_choose_new=int((choose & new).sum()),
               new_kinds=cl.pct(rows, see | drew | sm | who | more | choose),
               n_new_kinds=int((see | drew | sm | who | more | choose).sum()))
    if WORLD in REAL_WORLDS:                                 # desk_world9.py and 10: real things, and its own drawing of a thing shown
        own, real = rows[:, 3] == dw6.TURNS.index(dw6.OWN), (rows[:, 9] & dw6.REAL) > 0
        out.update(see_clean=cl.pct(rows, see & ~real), n_see_clean=int((see & ~real).sum()),
                   see_real=cl.pct(rows, see & real), n_see_real=int((see & real).sum()),
                   see_real_new=cl.pct(rows, see & real & new), n_see_real_new=int((see & real & new).sum()),
                   own=cl.pct(rows, own), n_own=int(own.sum()), own_real=cl.pct(rows, own & real),
                   n_own_real=int((own & real).sum()), own_clean=cl.pct(rows, own & ~real),
                   own_new=cl.pct(rows, own & new), n_own_new=int((own & new).sum()),
                   own_real_new=cl.pct(rows, own & real & new), n_own_real_new=int((own & real & new).sum()),
                   own_path=cl.pct(rows, own & path), new_kinds=cl.pct(rows, see | own), n_new_kinds=int((see | own).sum()))
    return out


def use_world(n):
    """Point this script and circuit_v1 at picture world n, for this process."""
    global dw, WORLD
    assert n in WORLDS, f"the picture world is one of {sorted(WORLDS)}"
    WORLD = n
    if n == 1:
        dw = v1.dw = _WORLD1["dw"]
        v1.drawings = _WORLD1["drawings"]
        v1.SAMPLE, v1.SAMPLE_WANT = _WORLD1["sample"]
    else:
        dw = v1.dw = _WIDE[n][0]
        v1.drawings = drawings6 if n >= 6 else drawings2
        v1.SAMPLE, v1.SAMPLE_WANT = _WIDE[n][1], _WIDE[n][2]


def world_of(set_):
    p = v1.OUT / set_ / "world.txt"
    return int(p.read_text().split()[0]) if p.exists() else 1


def set_world(set_, n):
    """Write the set's picture world down, once. A set keeps the world its first run was launched with."""
    p = v1.OUT / set_ / "world.txt"
    if p.exists() or any((v1.OUT / set_).glob("*.json")):
        assert world_of(set_) == n, f"set {set_} is of picture world {world_of(set_)}; it cannot be run with world {n}"
    elif n != 1:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"{n}\n")


def parse_plan(text):
    """'12000x64x256,12000x16x1024' -> [(12000, 64, 256), (12000, 16, 1024)]: a stage's updates, readers, characters."""
    plan = [tuple(int(v) for v in part.split("x")) for part in text.split(",")]
    assert plan and all(len(p) == 3 and min(p) > 0 and p[0] % 100 == 0 for p in plan), \
        "a stage is UPDATESxREADERSxCHARACTERS, its updates a whole number of hundreds"
    return plan


def stage_shape(out, k, plan):
    """Stage k's readers and stretch, and who said so: the plan, or for a stage after the first next_stage.txt."""
    f = out / "next_stage.txt"
    if k > 0 and f.exists():
        B, L = (int(v) for v in f.read_text().split()[0].split("x"))
        return B, L, "next_stage.txt"
    return plan[k][1], plan[k][2], "the plan"


# ------------------------------------------------------------------------------------ the text, written as it is read
class Stream:
    """One stage's practice text. Reader b reads piece after piece; a piece is desk_world's practice reader number
    seed, stage * LANE + b, j read from its first character (the start of a session), and lasts n updates, n drawn
    with chance p of ending after each. p is P_256 for 256 characters and in proportion for other stretches, so the
    characters between two rests are the same on average whatever the stretch (circuit_lang4.py's rule)."""

    def __init__(self, seed, stage, B, L):
        self.seed, self.stage, self.B, self.L = seed, stage, B, L
        self.p = min(1.0, P_256 * L / 256)
        self.rng = np.random.default_rng([seed, stage, 7919])
        self.j, self.n, self.pos, self.buf = [0] * B, [0] * B, [0] * B, [None] * B

    def _piece(self, b, j, n):
        return dw.reader(dw.PRACTICE_FROM + self.seed * 10 ** 9 + (self.stage * LANE + b) * 10 ** 6 + j, n * self.L + 1)

    def next(self):
        """One update's text: x and y, (B, L), what each reader reads and the character that follows each; rest,
        (B,), True where the reader starts a new piece and so is put to rest first."""
        B, L = self.B, self.L
        x, y, rest = np.empty((B, L), np.int64), np.empty((B, L), np.int64), np.zeros(B, bool)
        for b in range(B):
            if self.buf[b] is None or self.pos[b] >= self.n[b] * L:
                self.n[b] = int(self.rng.geometric(self.p))
                self.buf[b], self.pos[b], rest[b] = self._piece(b, self.j[b], self.n[b]), 0, True
                self.j[b] += 1
            i = self.pos[b]
            x[b], y[b] = self.buf[b][i:i + L], self.buf[b][i + 1:i + L + 1]
            self.pos[b] = i + L
        return x, y, rest

    def state(self):
        return dict(stage=self.stage, B=self.B, L=self.L, rng=self.rng.bit_generator.state, j=list(self.j),
                    n=list(self.n), pos=list(self.pos))

    @classmethod
    def from_state(cls, seed, s):
        me = cls(seed, s["stage"], s["B"], s["L"])
        me.rng.bit_generator.state = s["rng"]
        me.j, me.n, me.pos = list(s["j"]), list(s["n"]), list(s["pos"])
        me.buf = [me._piece(b, me.j[b] - 1, me.n[b]) if me.n[b] else None for b in range(me.B)]
        return me


def cal_text(seed):
    """What start_up reads: the first CAL_T3 characters of CAL_B practice readers of their own, whatever the plan."""
    return np.stack([dw.reader(dw.PRACTICE_FROM + seed * 10 ** 9 + CAL_LANE * 10 ** 6 + b, c3.CAL_T3)
                     for b in range(cl.CAL_B)])


def tile(st, n):
    """A state of some readers handed to n readers: reader i gets the state of reader i mod how many there were."""
    if st is None:
        return None
    if isinstance(st, dict):
        return {k: v.repeat(-(-n // v.shape[0]), 1)[:n] for k, v in st.items()}
    return st.repeat(1, -(-n // st.shape[1]), 1)[:, :n]


class FastArm(c7r.Arm):
    """circuit_lang7r's arm (the loop cells' and the reset line's numbers in an Adam group of their own), with those
    numbers' starting rate given by the caller in place of that script's constant."""
    new_rate = c7r.NEW_RATE

    def groups(self, lr0):
        keep, c7r.NEW_RATE = c7r.NEW_RATE, self.new_rate
        try:
            return super().groups(lr0)
        finally:
            c7r.NEW_RATE = keep


def slim(st):
    """The state with every tensor copied out on its own. A state's tensors are slices of a whole stretch's
    voltages, and torch.save writes the whole stretch for each slice (run 2's states are 477 MB each for a few
    megabytes of charges). The copies hold the same numbers to the bit."""
    if isinstance(st, dict):
        return {k: slim(v) for k, v in st.items()}
    if isinstance(st, (list, tuple)):
        return type(st)(slim(v) for v in st)
    return st.detach().clone() if torch.is_tensor(st) else st


def make_arm(name, seed, dev, target=None, cal=None, new=None):
    """circuit_lang3's arm, or circuit_lang6's or circuit_lang7's if the name is one of theirs. `new`, for
    circuit_lang7's arms only: the starting rate of the loop cells' and the reset line's numbers (--new), as in
    circuit_lang7r.py; without it they step with the rest of the bank's own numbers."""
    if new is not None:
        assert name in c7.ARMS, "--new is the rate of the loop cells' and the reset line's numbers: arms CFB, CFL, CFR"
        arm = FastArm(name, seed, dev, target, cal)
        arm.new_rate = new
        return arm
    return (c7.Arm if name in c7.ARMS else c6.Arm if name in c6.ARMS else c3.Arm)(name, seed, dev, target, cal)


def load(set_, name, seed, dev="cpu"):
    """A finished run's network as its practice left it (circuit_v1.load, for the arms with links too). It leaves
    the other scripts pointed at desk_world's text; circuit_v1.unpoint() puts them back."""
    r = json.loads((v1.OUT / set_ / f"{name}_s{seed}.json").read_text())
    v1.point(r["asked"], r["stretch"])
    arm = make_arm(name, seed, dev, target=r["asked"])
    arm.net.load_state_dict(torch.load(v1.net_path(set_, name, seed), map_location=dev))
    return arm


def place_path(set_, name, seed):
    return c3.NETS / f"v1_{set_}_{name}_s{seed}_place.pt"


# ------------------------------------------------------------------------------------ practice
def practise(set_, name, seed, dev, lr0, numbers, plan, stop=None, quiet=False, places=True, save_every=SAVE_EVERY,
             own=None, new=None):
    """The practice described at the top. Returns the arm, the log, the seconds, the last state and the stages as
    they were run. With places, carries on from a saved place if there is one and saves its own as it goes.
    lr0 is the circuit's starting rate. An arm with links that remember (circuit_lang6's) also needs `own`, the
    starting rate of the bank's own numbers; its circuit rate is circuit_lang6's, and lr0 has to be that rate.
    `new`: see make_arm."""
    banked = name in BANKED
    assert not banked or (own and lr0 == c6.circuit_rate()), "an arm with links needs --own, and --lr at the circuit's rate"
    base = own if banked else lr0                            # what the groups' scales are measured against
    total = sum(p[0] for p in plan)
    end = min(stop or total, total)
    edges = np.cumsum([p[0] for p in plan])
    out, place = v1.OUT / set_, place_path(set_, name, seed)
    out.mkdir(parents=True, exist_ok=True)
    v1.point(numbers, 256, total)
    arm = make_arm(name, seed, dev, cal=torch.from_numpy(cal_text(seed).astype(np.int64)), new=new)
    opt = torch.optim.Adam(arm.groups(base))
    ids_t, spans_t = cl.test_text(dw.PRACTICE_TURNS)
    u0, log, recent, spent, used, stream, st = 0, [], [], 0.0, [], None, None
    if places and place.exists():
        ck = torch.load(place, map_location=dev, weights_only=False)
        assert (ck["arm"], ck["seed"], ck["lr"], ck["numbers"], ck.get("own"), ck.get("new")) \
            == (name, seed, lr0, numbers, own, new) \
            and [list(p) for p in plan][:1] == ck["plan"][:1] and total == sum(p[0] for p in ck["plan"]), \
            "the saved place is another run's"
        arm.net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        u0, log, recent, spent, used, st = ck["update"], ck["log"], ck["recent"], ck["seconds"], ck["used"], ck["st"]
        stream = Stream.from_state(seed, ck["stream"])
    if not quiet:
        print(f"circuit_v1_long {name} s{seed}: {arm.numbers:,} trained numbers, size {arm.size}; updates {u0 + 1:,} to "
              f"{end:,} of {total:,}, plan {','.join('x'.join(map(str, p)) for p in plan)}, lr {lr0}"
              + (f", the links' own {own}" if banked else "") + (f", the loop's and reset line's {new}" if new else "")
              + (f"; carrying on from the place saved at update {u0:,}" if u0 else ""), flush=True)
    t0 = time.perf_counter()
    for u in range(u0, end):
        k = int(np.searchsorted(edges, u, side="right"))
        if stream is None or stream.stage != k:
            B, L, why = stage_shape(out, k, plan)
            stream, st = Stream(seed, k, B, L), arm.start(B)
            used.append(dict(stage=k, first_update=u + 1, readers=B, stretch=L, by=why))
            if not quiet:
                print(f"{time.strftime('%H:%M:%S')} {name} s{seed} stage {k + 1} from update {u + 1}: {B} readers x {L} "
                      f"characters ({why})", flush=True)
        x, y, rest = stream.next()
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        st = arm.rest(st, torch.from_numpy(rest).to(dev))
        if arm.trims and u % c3.TRIM_EVERY == 0:
            c3.trim(arm.net, x, st)
        for gr in opt.param_groups:
            gr["lr"] = base * gr["scale"] * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / total)))
        lg, st = arm.run(x, st, train=True)
        loss = F.cross_entropy(lg.reshape(-1, c3.V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(arm.live, 1.0)
        opt.step()
        recent.append(float(loss.detach()) / LN2)
        if not math.isfinite(recent[-1]):
            print("the loss is not a number: stopped", flush=True)
            break
        if (u + 1) % 100 == 0:
            row = dict(update=u + 1, bits=round(float(np.mean(recent)), 4))
            recent = []
            if (u + 1) % LOOK_EVERY == 0 or u + 1 == end:
                row["told"], row["test_bits"] = cl.quick(arm, ids_t, spans_t)
            log.append(row)
            if not quiet and "told" in row:
                dt = (time.perf_counter() - t0) / (u + 1 - u0)
                print(f"{time.strftime('%H:%M:%S')} {name} s{seed} update {u + 1:6d}/{total}  practice {row['bits']:.4f} "
                      f"bits  told-questions {row['told']}%  {dt:.3f} s/update", flush=True)
        if places and ((u + 1) % save_every == 0 or u + 1 == end):
            place.parent.mkdir(parents=True, exist_ok=True)
            tmp = place.with_suffix(".tmp")
            torch.save(dict(arm=name, seed=seed, lr=lr0, own=own, new=new, numbers=numbers, plan=[list(p) for p in plan],
                            update=u + 1,
                            net=arm.net.state_dict(), opt=opt.state_dict(), st=slim(st), log=log, recent=recent, used=used,
                            seconds=spent + time.perf_counter() - t0, stream=stream.state()), tmp)
            os.replace(tmp, place)
    return arm, log, spent + time.perf_counter() - t0, st, used


# ------------------------------------------------------------------------------------ closed and opened again
def say_on(arm, lines, st, max_len=80):
    """circuit_lang.say from a given state: the replies, and the state after them."""
    dev, out = arm.dev, []
    was, cl.FAST["on"] = cl.FAST["on"], False
    try:
        with torch.no_grad():
            for q in lines:
                ids = torch.from_numpy(dw.encode(f"Q: {q}\nA: ").astype(np.int64)).to(dev)[None]
                lg, st = arm.run(ids, st)
                nxt, reply = int(lg[0, -1].argmax()), []
                while nxt != 0 and len(reply) < max_len:     # symbol 0 is the newline
                    reply.append(nxt)
                    lg, st = arm.run(torch.tensor([[nxt]], device=dev), st)
                    nxt = int(lg[0, -1].argmax())
                lg, st = arm.run(torch.tensor([[0]], device=dev), st)
                out.append(dw.decode(reply))
    finally:
        cl.FAST["on"] = was
    return out, st


def reopened(arm, name, seed, numbers):
    """The sample session's lines after the first HALF, typed straight on, and typed to a second network built
    from files: the first one's numbers and its charges as they stood after line HALF. How many replies are the
    same to the character."""
    first, st = say_on(arm, v1.SAMPLE[:HALF], arm.start(1))
    with tempfile.TemporaryDirectory() as tmp:
        torch.save(arm.net.state_dict(), Path(tmp) / "net.pt")
        torch.save(st, Path(tmp) / "state.pt")
        on, _ = say_on(arm, v1.SAMPLE[HALF:], st)
        twin = make_arm(name, seed, arm.dev, target=numbers)
        twin.net.load_state_dict(torch.load(Path(tmp) / "net.pt", map_location=arm.dev))
        again, _ = say_on(twin, v1.SAMPLE[HALF:], torch.load(Path(tmp) / "state.pt", map_location=arm.dev))
    return dict(lines=len(on), same=sum(a == b for a, b in zip(on, again)), straight=first + on)


# ------------------------------------------------------------------------------------ one run
def run(set_, name, seed, dev, lr0, numbers, plan, tag="", stop=None, own=None, new=None):
    out, total = v1.OUT / set_, sum(p[0] for p in plan)
    try:
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        arm, log, seconds, st, used = practise(set_, name, seed, dev, lr0, numbers, plan, stop=stop, places=not tag,
                                               own=own, new=new)
        res = dict(set=set_, arm=name, seed=seed, lr=lr0, own_lr=own, new_lr=new, updates=len(log) * 100, numbers=arm.numbers,
                   asked=numbers, size=arm.size, readers=used[-1]["readers"], stretch=used[-1]["stretch"],
                   plan=[list(p) for p in plan], stages=used, symbols=dw.V, log=log, seconds=round(seconds, 1),
                   device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", marks=marks_of(set_) or MARKS,
                   world=WORLD)
        if dev == "cuda":
            res["card_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        if tag:
            fname = f"{tag}{name}_s{seed}_lr{(own if own else lr0):g}"
            res["s_per_update"] = round(seconds / min(stop or total, total), 4)
            (out / f"{fname}.json").write_text(json.dumps(res, indent=1))
            print(f"[{set_} {fname}] practice bits, updates {len(log) * 100 - 99}-{len(log) * 100}: "
                  f"{log[-1]['bits'] if log else None}; {res['s_per_update']:.3f} s/update"
                  + (f"; {res['card_gb']} GB of the card at most" if dev == "cuda" else ""), flush=True)
            return
        if len(log) * 100 < total:
            print(f"[{set_} {name}_s{seed}] stopped at update {len(log) * 100:,} of {total:,}; its place is saved", flush=True)
            return
        st_all = st if used[-1]["readers"] == cl.TEST_B else tile(st, cl.TEST_B)
        res["fresh"], res["long"] = v1.bench(arm, dw.PRACTICE_TURNS), v1.bench(arm, dw.LONG_TURNS)
        res["fresh_on"], res["long_on"] = v1.bench(arm, dw.PRACTICE_TURNS, st_all), v1.bench(arm, dw.LONG_TURNS, st_all)
        res["sample"] = cl.say(arm, v1.SAMPLE)
        res["reopened"] = reopened(arm, name, seed, numbers)
        if name in BANKED:                                   # is it the links: wiped at every line end, and cut
            tests = [("fresh_wiped", arm.net, "wipe"), ("fresh_cut", arm.net, "cut_links")]
            if name in c7.ARMS:                              # is it the loop, is it the reset line
                loop, reset = c7.PARTS[name]
                tests += [("fresh_noloop", arm.net.links, "cut_loop")] * loop + [("fresh_noreset", arm.net.links, "no_reset")] * reset
            for key, where, flag in tests:
                setattr(where, flag, True)
                try:
                    res[key] = v1.bench(arm, dw.PRACTICE_TURNS)
                finally:
                    setattr(where, flag, False)
            if name in c7.ARMS:
                res["look_end"] = c7.look(arm.net, torch.from_numpy(dw.readers(seed, 16, 2049)[:, :2048].astype(np.int64)).to(dev))
            else:
                res["look_end"] = c6.look(arm.net, torch.from_numpy(dw.readers(seed, 16, 513)[:, :512].astype(np.int64)).to(dev))
        c3.NETS.mkdir(parents=True, exist_ok=True)
        torch.save(arm.net.state_dict(), v1.net_path(set_, name, seed))
        torch.save(slim(st), c3.NETS / f"v1_{set_}_{name}_s{seed}_state.pt")
        (out / f"{name}_s{seed}.json").write_text(json.dumps(res, indent=1))
        f, d = res["fresh"], res["fresh"]["draw"]
        print(f"[{set_} {name}_s{seed}] from rest: told {f['told']}% (11 turns or more: {f['gap']['11+']}%) not-told "
              f"{f['untold']}% long {res['long']['told']}% bits {f['bits']}; drawn from what was told {d['told']}% (after a "
              f"change {d['told_after_change']}%), asked outright {d['outright']}% (held-back pictures {d['outright_new']}%); "
              f"carried on: told {res['fresh_on']['told']}%; opened again: {res['reopened']['same']} of "
              f"{res['reopened']['lines']} replies the same"
              + (f"; links wiped at line ends: told {res['fresh_wiped']['told']}%, bank cut: told {res['fresh_cut']['told']}%"
                 if "fresh_wiped" in res else "")
              + (f"; loop cut: told {res['fresh_noloop']['told']}%" if "fresh_noloop" in res else "")
              + (f"; reset held shut: not-told {res['fresh_noreset']['untold']}%" if "fresh_noreset" in res else ""), flush=True)
    finally:
        v1.unpoint()


def peek(set_, name, seed, dev):
    """A run still practising, tested as it stands: its last saved place, on the fresh sessions from rest, with
    the drawings scored and the sample session typed. It reads the place and changes nothing of the run. The rate
    is still high in mid-practice, so this reads lower than the same network will at its end."""
    ck = torch.load(place_path(set_, name, seed), map_location=dev, weights_only=False)
    v1.point(ck["numbers"], 256)
    try:
        arm = make_arm(name, seed, dev, target=ck["numbers"])
        arm.net.load_state_dict(ck["net"])
        res = dict(set=set_, arm=name, seed=seed, update=ck["update"], total=sum(p[0] for p in ck["plan"]),
                   fresh=v1.bench(arm, dw.PRACTICE_TURNS), sample=cl.say(arm, v1.SAMPLE))
        (v1.OUT / set_ / f"peek_{name}_s{seed}_u{ck['update']}.json").write_text(json.dumps(res, indent=1))
        f, d = res["fresh"], res["fresh"]["draw"]
        print(f"[{set_} {name}_s{seed} at update {ck['update']:,} of {res['total']:,}] from rest: told {f['told']}% (11 turns "
              f"or more {f['gap']['11+']}%) not-told {f['untold']}% bits {f['bits']}; drawn from what was told {d['told']}% "
              f"(after a change {d['told_after_change']}%), asked outright {d['outright']}% (held-back pictures "
              f"{d['outright_new']}%); sample session {sum(a == b for a, b in zip(res['sample'], v1.SAMPLE_WANT))} of "
              f"{len(v1.SAMPLE)} right"
              + (f"; after a change of one word drawn {d['told_after_edit']}%, held-back pictures from memory {d['told_new']}%, "
                 f"questions about one word {d['one_word']}%" if "told_after_edit" in d else ""), flush=True)
        return res
    finally:
        v1.unpoint()


# ------------------------------------------------------------------------------------ several runs side by side
def launch(jobs, set_):
    """jobs: (log name, the arguments after the script's name). All are started at once and waited for."""
    logs = v1.OUT / set_ / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    live, bad = [], 0
    print(f"{time.strftime('%H:%M:%S')} {len(jobs)} runs side by side", flush=True)
    for name, args in jobs:
        log = open(logs / f"{name}.log", "a")
        cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_v1_long.py")] + args
        live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log, name))
    while live:
        time.sleep(5)
        for item in list(live):
            p, log, name = item
            if p.poll() is not None:
                log.close()
                live.remove(item)
                bad += p.returncode != 0
                print(f"{time.strftime('%H:%M:%S')} ended rc={p.returncode} {name}; {len(live)} running", flush=True)
    print(f"{time.strftime('%H:%M:%S')} all ended; {bad} with a non-zero return code", flush=True)
    return bad


# ------------------------------------------------------------------------------------ digest
def digest(set_):
    v1.digest(set_)
    out = v1.OUT / set_
    got = {(r["arm"], r["seed"]): r for r in (json.loads(p.read_text()) for p in sorted(out.glob("*_s?.json")))
           if "fresh" in r and "stages" in r}
    world = max((r.get("world", 1) for r in got.values()), default=1)
    wide = world > 1
    marks = marks_of(set_) or next((r["marks"] for r in got.values() if "marks" in r), MARKS)
    if wide:                                                 # circuit_v1.digest words its head for desk_world.py
        text = (out / "digest.txt").read_text()
        more = {2: "", 3: ", and that is said before it is drawn from memory (a drawing from memory is right only if "
                       "its words and its steps are)",
                5: ", that is said before it is drawn from memory, and whose legs are said before they are drawn, a "
                   "letter a leg (a drawing is right only if every character of its reply is: words, letters and steps)",
                4: ", that is said before it is drawn from memory, and whose legs are said before they are drawn, a "
                   "letter a leg (a drawing is right only if every character of its reply is: words, letters and steps); "
                   "half the drawings asked for outright are of a path named by its legs, and 'outright' here counts "
                   "only the requests that name a shape (the paths are in the drawings' tables and under the bar)"}
        more[6] = more[BASE6] + ("; about one turn in seven is of six new kinds (steps shown and named, what it last drew, "
                             "everything told about the person, who is in a room, a count compared, a picture of its "
                             "own choosing, which is scored from after the picture it is made to say), counted in none "
                             "of the older figures and scored apart in the drawings' tables and under the bar")
        for n_, kinds in ((7, "steps shown and named, what it last drew, a picture of its own choosing, which is scored "
                              "from after the picture it is made to say"),
                          (8, "everything told about the person, who is in a room, a count compared")):
            more[n_] = more[BASE6] + (f"; some turns are of three new kinds ({kinds}), counted in none of the older "
                                      "figures and scored apart in the drawings' tables and under the bar")
        more[9] = more[BASE6] + ("; about one turn in ten shows steps, a drawing's or a real thing's (a real thing is "
                                 "rough: some legs have a bump, a step to one side, a step on and a step back), to be "
                                 "named, the real thing called real, or to be drawn clean as its own drawing; these turns "
                                 "are counted in none of the older figures and scored apart in the drawings' tables and "
                                 "under the bar")
        more[10] = more[9].replace("about one turn in ten shows steps", "about one turn in twenty shows steps")
        more = more[world]
        text = text.replace("desk_world.py's text: talk_world's conversations with a picture in them",
                            f"{WORLDS[world]}'s text: talk_world's conversations with a picture in them, of four sizes, "
                            "that can be changed and asked about one word at a time" + more)
        text = text.replace("the eight pictures practice never shows", "the sixteen pictures practice never shows")
        (out / "digest.txt").write_text(text)
    L = ["", f"THE STAGES AND THE BAR (circuit_v1_long.py; {marks})"]
    for (a, s), r in sorted(got.items()):
        L.append(f"  {a} s{s}: " + "; ".join(f"from update {g['first_update']:,} {g['readers']} readers x {g['stretch']} "
                                           f"characters ({g['by']})" for g in r["stages"])
                 + f"; {r['seconds'] / 3600:.2f} hours" + (f", {r['card_gb']} GB of the card at most" if "card_gb" in r else ""))
    for a in sorted({a for a, _ in got}):
        rs = [r for (b, _), r in sorted(got.items()) if b == a]
        seeds = [r["seed"] for r in rs]
        rows = (("V0", "from rest and carried on agree within 10 points (questions about things told)",
                 [(r["fresh"]["told"], r["fresh_on"]["told"]) for r in rs],
                 lambda v: abs(v[0] - v[1]) <= BAR["v0"]),
                ("B1", f"questions about things told, sessions of 6-20 turns: {BAR['told']:g}% or more",
                 [r["fresh"]["told"] for r in rs], lambda v: v >= BAR["told"]),
                ("B2", f"the same, 11 turns or more after the thing was told or changed: {BAR['late']:g}% or more",
                 [r["fresh"]["gap"]["11+"] for r in rs], lambda v: v is not None and v >= BAR["late"]),
                ("B3", f"\"I don't know.\" about things not told: {BAR['untold']:g}% or more",
                 [r["fresh"]["untold"] for r in rs], lambda v: v >= BAR["untold"]),
                ("B4", f"sessions of 30-48 turns, never practised: {BAR['long']:g}% or more",
                 [r["long"]["told"] for r in rs], lambda v: v >= BAR["long"]),
                ("B5", f"draws the picture named in the request: {BAR['drawn']:g}% or more",
                 [r["fresh"]["draw"]["outright"] for r in rs], lambda v: v is not None and v >= BAR["drawn"]),
                ("B6", f"draws its picture again after a correction: {BAR['redrawn']:g}% or more"
                 + (" (any change of it: a correction of the whole picture or a change of one word)" if wide else ""),
                 [r["fresh"]["draw"]["told_after_change"] for r in rs], lambda v: v is not None and v >= BAR["redrawn"]),
                ("B8", "closed and opened again: the same replies and strokes",
                 [(r["reopened"]["same"], r["reopened"]["lines"]) for r in rs], lambda v: v[0] == v[1]))
        L.append(f"  arm {a}, seeds {seeds} (each line must hold on every seed; fresh sessions from rest unless said)")
        verdicts = {}
        for key, what, vals, good in rows:
            verdicts[key] = all(good(v) for v in vals)
            L.append(f"    {key}  {what}: {vals}: {'PASS' if verdicts[key] else 'FAIL'}")
        b7 = all(verdicts[k] for k in ("B1", "B2", "B3", "B4", "B5", "B6"))
        L.append(f"    B7  every line B1 to B6 by one and the same network on every seed: {'PASS' if b7 else 'FAIL'}")
        L.append("    beside the bar: drawn from what was told " + str([r["fresh"]["draw"]["told"] for r in rs])
                 + "; held-back pictures asked outright " + str([r["fresh"]["draw"]["outright_new"] for r in rs])
                 + "; the picture asked in words " + str([r["fresh"]["thread"]["picture"] for r in rs])
                 + "; bits a character " + str([r["fresh"]["bits"] for r in rs]))
        if wide:
            dr = [r["fresh"]["draw"] for r in rs]
            L.append("    the wider picture world: held-back pictures drawn from what was told "
                     + str([d["told_new"] for d in dr]) + " (practised ones " + str([d["told_old"] for d in dr])
                     + "); practised pictures asked outright " + str([d["outright_old"] for d in dr])
                     + "; drawn again after a correction of the whole picture " + str([d["told_after_correction"] for d in dr])
                     + " (" + str(dr[0]["n_after_correction"]) + " replies), after a change of one word "
                     + str([d["told_after_edit"] for d in dr]) + " (" + str(dr[0]["n_after_edit"]) + " replies; of held-back "
                     "pictures " + str([d["told_after_edit_new"] for d in dr]) + "); the reply to a change of one word, "
                     "which says the whole picture " + str([d["says_edit"] for d in dr]) + " (when the change makes a "
                     "held-back picture " + str([d["says_edit_new"] for d in dr]) + ", " + str(dr[0]["n_says_edit_new"])
                     + " replies; to a change of the whole picture "
                     + str([d["says_correction"] for d in dr]) + "); questions about one word of the picture "
                     + str([d["one_word"] for d in dr]) + " (about the whole picture " + str([d["whole_words"] for d in dr]) + ")")
            if all("path" in d for d in dr):
                L.append("    paths (a drawing asked for by its legs): practised paths " + str([d["path_old"] for d in dr])
                         + "; practised legs at a size held back " + str([d["path_new_size"] for d in dr]) + " ("
                         + str(dr[0]["n_path_new_size"]) + " replies; the held-back pictures asked for as paths among them "
                         + str([d["path_of_held"] for d in dr]) + ", " + str(dr[0]["n_path_of_held"]) + " replies); legs never "
                         "practised at any size " + str([d["path_never"] for d in dr]) + " (" + str(dr[0]["n_path_never"])
                         + " replies); every path " + str([d["path"] for d in dr]) + " (" + str(dr[0]["n_path"]) + " replies)")
        if wide and all("see" in r["fresh"]["draw"] for r in rs):
            dr = [r["fresh"]["draw"] for r in rs]
            col = lambda k: str([d[k] for d in dr])  # noqa: E731
            n_of = dr[0]
            parts = []                                       # only the kinds this set's text asks
            if n_of["n_see"]:
                parts.append(f"steps shown and named {col('see')} ({n_of['n_see']} replies; held-back ones {col('see_new')}, "
                             f"{n_of['n_see_new']} replies; shapes {col('see_shape')}, paths {col('see_path')})")
            if n_of["n_drew"]:
                parts.append(f"what it last drew {col('drew')} ({n_of['n_drew']}; nothing drawn yet {col('drew_none')})")
            if n_of["n_sum"]:
                parts.append(f"everything told about the person {col('sum')} ({n_of['n_sum']}; nothing told {col('sum_none')})")
            if n_of["n_who"]:
                parts.append(f"who is in a room {col('who')} ({n_of['n_who']}; nobody known there {col('who_none')})")
            if n_of["n_more"]:
                parts.append(f"a count against a number {col('more')} ({n_of['n_more']}), against another count "
                             f"{col('more_two')} ({n_of['n_more_two']}; a count not told {col('more_none')})")
            if n_of["n_choose"]:
                parts.append(f"a picture of its own choosing, drawn as said {col('choose')} ({n_of['n_choose']}; held-back "
                             f"ones {col('choose_new')}, {n_of['n_choose_new']})")
            if n_of.get("n_own"):
                parts.append(f"a drawing shown and named {col('see_clean')} ({n_of['n_see_clean']}); a real thing shown, "
                             f"called real and named {col('see_real')} ({n_of['n_see_real']}; held-back ones "
                             f"{col('see_real_new')}, {n_of['n_see_real_new']}); its own drawing of a thing shown "
                             f"{col('own')} ({n_of['n_own']}; of a real thing {col('own_real')}, {n_of['n_own_real']}; of a "
                             f"drawing {col('own_clean')}; of a held-back thing {col('own_new')}, {n_of['n_own_new']}; of a "
                             f"held-back real thing {col('own_real_new')}, {n_of['n_own_real_new']}; of a path "
                             f"{col('own_path')})")
            parts.append(f"every new turn {col('new_kinds')} ({n_of['n_new_kinds']})")
            L.append("    the new kinds of turn (each with something to say; its empty reply apart): " + "; ".join(parts))
        if all("fresh_wiped" in r for r in rs):
            L.append("    the links: questions about things told with every link wiped at every line end "
                     + str([r["fresh_wiped"]["told"] for r in rs]) + ", with the bank cut "
                     + str([r["fresh_cut"]["told"] for r in rs]) + "; drawn from what was told, wiped "
                     + str([r["fresh_wiped"]["draw"]["told"] for r in rs]) + "; the bank's own rate "
                     + str([r["own_lr"] for r in rs]))
        if all("fresh_noloop" in r for r in rs):
            L.append("    the loop: with the loop cut, questions about things told " + str([r["fresh_noloop"]["told"] for r in rs])
                     + "; drawn from what was told " + str([r["fresh_noloop"]["draw"]["told"] for r in rs]))
        if all("fresh_noreset" in r for r in rs):
            if any(r.get("new_lr") for r in rs):
                L.append("    the loop's and the reset line's own numbers start at rate " + str([r.get("new_lr") for r in rs])
                         + " (the rest of the bank's own at " + str([r["own_lr"] for r in rs]) + ")")
            L.append("    the reset line: held shut, \"I don't know.\" " + str([r["fresh_noreset"]["untold"] for r in rs])
                     + "; its mean pull on an empty line and on other line ends "
                     + str([(r["look_end"].get("reset_at_empty_line"), r["look_end"].get("reset_at_other_line_ends")) for r in rs]))
        if len(rs) < 3:
            L.append(f"    only {len(rs)} of three seeds are in: no line above is a verdict yet")
    text = "\n".join(L) + "\n"
    with open(out / "digest.txt", "a") as fh:
        fh.write(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def check():
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    s = Stream(3, 0, 4, 64)
    seen, rests, shift = [], [], True
    for u in range(60):
        if u == 25:
            kept = json.loads(json.dumps(s.state()))
        x, y, rest = s.next()
        seen.append(x.copy())
        rests.append(rest.copy())
        shift &= bool((x[:, 1:] == y[:, :-1]).all())
    heads = all(dw.decode(seen[u][b, :3].astype(np.uint8)) == "Q: " for u in range(60) for b in range(4) if rests[u][b])
    whole = "".join(dw.decode(np.concatenate([seen[u][b] for u in range(60)]).astype(np.uint8)) for b in range(4))
    t = Stream.from_state(3, kept)
    carried = all((t.next()[0] == seen[u]).all() for u in range(25, 60))
    other = Stream(3, 1, 4, 64).next()[0]
    n_rest = int(np.sum(rests))
    tell("1. the text written as it is read: y is x one character on, a reader put to rest starts a session, no "
         "held-back picture is in it, a saved place carries on with the same text, another stage reads other text",
         shift and heads and bool(rests[0].all()) and not any(dw.words(p) in whole for p in dw.HELD) and carried
         and not (other == seen[0]).all() and int(max(v.max() for v in seen)) < dw.V - 1,
         f"{n_rest} starts in 60 updates of 4 readers x 64 characters (chance {s.p:.4f} an update)")
    big = Stream(5, 2, 16, 1024)
    tell("2. a stretch four times as long ends a piece four times as often, and a plan is read as written",
         abs(big.p - 4 * Stream(5, 0, 64, 256).p) < 1e-12 and parse_plan("200x64x256,100x16x1024") == [(200, 64, 256), (100, 16, 1024)]
         and tile(dict(a=torch.arange(8.0).view(4, 2)), 6)["a"].shape == (6, 2) and tile(torch.zeros(1, 4, 3), 6).shape == (1, 6, 3))
    keep = (v1.OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS)
    good3 = good4 = good5 = good6 = good7 = good8 = False
    note3 = note4 = note6 = note7 = note8 = ""
    with tempfile.TemporaryDirectory() as tmp:
        v1.OUT, c3.NETS = Path(tmp) / "res", Path(tmp) / "nets"
        cl.TEST_B, cl.TEST_CHARS = 8, 3000
        try:
            plan = parse_plan("100x8x64,100x2x256")
            (v1.OUT / "toyB").mkdir(parents=True)
            (v1.OUT / "toyB" / "next_stage.txt").write_text("8x64\n")
            torch.manual_seed(0)
            run("toyA", "CH", 1, "cpu", 0.125, 60_000, plan)
            ra = json.loads((v1.OUT / "toyA" / "CH_s1.json").read_text())
            run("toyB", "CH", 1, "cpu", 0.125, 60_000, plan)
            rb = json.loads((v1.OUT / "toyB" / "CH_s1.json").read_text())
            digest("toyA")
            pk = peek("toyA", "CH", 1, "cpu")
            arm = v1.load("toyA", "CH", 1)
            said = cl.say(arm, v1.SAMPLE[:3])
            v1.unpoint()
            dg = (v1.OUT / "toyA" / "digest.txt").read_text()
            good3 = [(g["readers"], g["stretch"], g["by"]) for g in ra["stages"]] == [(8, 64, "the plan"), (2, 256, "the plan")] \
                and [(g["readers"], g["stretch"], g["by"]) for g in rb["stages"]] == [(8, 64, "the plan"), (8, 64, "next_stage.txt")] \
                and ra["updates"] == 200 and ra["stretch"] == 256 and len(ra["sample"]) == len(v1.SAMPLE) \
                and ra["fresh"]["draw"]["n_outright"] > 0 and said == ra["sample"][:3] and "B8" in dg and "THE STAGES" in dg \
                and ra["log"][99 // 100]["update"] == 100 and ra["log"] != rb["log"] and ra["log"][0] == rb["log"][0] \
                and pk["update"] == 200 and pk["fresh"]["told"] == ra["fresh"]["told"] and pk["sample"] == ra["sample"]
            note3 = f"practice bits at updates 100 and 200: {ra['log'][0]['bits']}, {ra['log'][1]['bits']}"
            good5 = ra["reopened"]["same"] == ra["reopened"]["lines"] == len(v1.SAMPLE) - HALF \
                and ra["reopened"]["straight"] == ra["sample"]
            # a run stopped and carried on from its saved place ends with the same numbers as one never stopped
            a1 = practise("toyC", "CH", 2, "cpu", 0.125, 60_000, plan, quiet=True, save_every=50)[0]
            v1.unpoint()
            practise("toyD", "CH", 2, "cpu", 0.125, 60_000, plan, quiet=True, stop=150, save_every=50)
            v1.unpoint()
            ck = torch.load(place_path("toyD", "CH", 2), weights_only=False)
            a2, log2, _, _, used2 = practise("toyD", "CH", 2, "cpu", 0.125, 60_000, plan, quiet=True, save_every=50)
            v1.unpoint()
            sa, sb = a1.net.state_dict(), a2.net.state_dict()
            good4 = ck["update"] == 150 and all(torch.equal(sa[k], sb[k]) for k in sa) and len(log2) == 2 \
                and [g["first_update"] for g in used2] == [1, 101]
            note4 = f"{len(sa)} tensors compared"
            threads = torch.get_num_threads()                # with more than one thread two identical runs of an arm
            torch.set_num_threads(1)                         # with links already differ in their last digits
            run("toyF", "CFH", 1, "cpu", 0.125, 120_000, plan, own=0.005)
            rf = json.loads((v1.OUT / "toyF" / "CFH_s1.json").read_text())
            digest("toyF")
            armf = load("toyF", "CFH", 1)
            saidf = cl.say(armf, v1.SAMPLE[:3])
            v1.unpoint()
            f1 = practise("toyG", "CFH", 2, "cpu", 0.125, 120_000, plan, quiet=True, save_every=50, own=0.005)[0]
            v1.unpoint()
            practise("toyH", "CFH", 2, "cpu", 0.125, 120_000, plan, quiet=True, stop=150, save_every=50, own=0.005)
            v1.unpoint()
            ckf = torch.load(place_path("toyH", "CFH", 2), weights_only=False)
            f2 = practise("toyH", "CFH", 2, "cpu", 0.125, 120_000, plan, quiet=True, save_every=50, own=0.005)[0]
            v1.unpoint()
            fa, fb = f1.net.state_dict(), f2.net.state_dict()
            good6 = "fresh_wiped" in rf and "fresh_cut" in rf and rf["own_lr"] == 0.005 and saidf == rf["sample"][:3] \
                and rf["reopened"]["same"] == rf["reopened"]["lines"] and "links" in ckf["st"] and ckf["own"] == 0.005 \
                and all(torch.equal(fa[k], fb[k]) for k in fa) and "the links:" in (v1.OUT / "toyF" / "digest.txt").read_text()
            note6 = f"{rf['numbers']:,} numbers; {len(fa)} tensors compared, on one processor thread"
            run("toyK", "CFB", 1, "cpu", 0.125, 120_000, plan, own=0.005)
            rk = json.loads((v1.OUT / "toyK" / "CFB_s1.json").read_text())
            v1.unpoint()
            digest("toyK")
            armk = load("toyK", "CFB", 1)
            saidk = cl.say(armk, v1.SAMPLE[:3])
            v1.unpoint()
            k1 = practise("toyL", "CFB", 2, "cpu", 0.125, 120_000, plan, quiet=True, save_every=50, own=0.005)[0]
            v1.unpoint()
            practise("toyM", "CFB", 2, "cpu", 0.125, 120_000, plan, quiet=True, stop=150, save_every=50, own=0.005)
            v1.unpoint()
            ckk = torch.load(place_path("toyM", "CFB", 2), weights_only=False)
            k2 = practise("toyM", "CFB", 2, "cpu", 0.125, 120_000, plan, quiet=True, save_every=50, own=0.005)[0]
            v1.unpoint()
            ka, kb = k1.net.state_dict(), k2.net.state_dict()
            dgk = (v1.OUT / "toyK" / "digest.txt").read_text()
            good7 = "fresh_noloop" in rk and "fresh_noreset" in rk and "reset_at_empty_line" in rk["look_end"] \
                and saidk == rk["sample"][:3] and rk["reopened"]["same"] == rk["reopened"]["lines"] and "lread" in ckk["st"] \
                and all(torch.equal(ka[k], kb[k]) for k in ka) and "the loop:" in dgk and "the reset line:" in dgk
            note7 = f"{rk['numbers']:,} numbers; {len(ka)} tensors compared, on one processor thread"
            # the loop's and the reset line's numbers at a rate of their own (--new), and states saved without ballast
            run("toyN", "CFB", 1, "cpu", 0.125, 120_000, plan, own=0.005, new=0.02)
            rn = json.loads((v1.OUT / "toyN" / "CFB_s1.json").read_text())
            ckn = torch.load(place_path("toyN", "CFB", 1), weights_only=False)
            v1.unpoint()
            try:
                practise("toyN", "CFB", 1, "cpu", 0.125, 120_000, plan, quiet=True, own=0.005)
                refused_n = False
            except AssertionError:
                refused_n = True
            v1.unpoint()
            v1.point(120_000, 256)
            armn = make_arm("CFB", 1, "cpu", new=0.02)
            gs = armn.groups(0.005)
            names_new = {n for n, _ in armn.net.links.named_parameters() if n.startswith(c7r.NEW)}
            ids_new = {id(q) for n, q in armn.net.links.named_parameters() if n in names_new}
            lean = slim(ckn["st"])
            flat = lambda t: [t] if torch.is_tensor(t) else [x for v in (t.values() if isinstance(t, dict) else t) for x in flat(v)]  # noqa: E731
            v1.unpoint()
            digest("toyN")
            good7 = good7 and rn["new_lr"] == 0.02 and ckn["new"] == 0.02 and refused_n and rn["log"] != rk["log"] \
                and len(gs) == 3 and gs[2]["lr"] == 0.02 and {id(q) for q in gs[2]["params"]} == ids_new and len(names_new) >= 5 \
                and not ({id(q) for q in gs[1]["params"]} & ids_new) and c7r.NEW_RATE == 0.002 \
                and all(t.untyped_storage().nbytes() == t.numel() * t.element_size() for t in flat(lean)) \
                and all(torch.equal(a_, b_) for a_, b_ in zip(flat(lean), flat(ckn["st"]))) \
                and "start at rate" in (v1.OUT / "toyN" / "digest.txt").read_text()
            note7 += f"; with --new, {len(names_new)} tensors of the bank step at their own rate"
            # the wider picture world: a set of world 2 practises and is tested on desk_world2's text
            set_world("toyW", 2)
            use_world(world_of("toyW"))
            sw = Stream(3, 0, 8, 256)
            got = [sw.next()[0] for _ in range(40)]
            wtext = "".join(dw.decode(np.concatenate([g[b] for g in got]).astype(np.uint8)) for b in range(8))
            ids, spans = dw.readers(4242, 8, 40_001, dw.PRACTICE_TURNS, spans=True)
            texts = [dw.decode(np.asarray(ids[b]).astype(np.uint8)) for b in range(8)]

            def scored(wrong):
                """drawings2 when every reply is right but those whose question `wrong` picks."""
                ok = np.ones((8, 40_000), bool)
                for b, sp in enumerate(spans):
                    for a, e in sp[:, :2]:
                        if wrong(texts[b][texts[b].rfind("Q: ", 0, a) + 3:a - 4]):
                            ok[b, a - 1:e - 1] = False
                return drawings2(cl.replies(ok, spans))

            d_all = scored(lambda q: False)
            d_make = scored(lambda q: q.startswith("Make "))
            d_one = scored(lambda q: q in dw2.ASK_ONE)
            d_no = scored(lambda q: q.startswith("No, my picture"))
            counts = [d_all[k] for k in ("n_after_correction", "n_after_edit", "n_one_word", "n_says_edit", "n_told_new",
                                         "n_says_edit_new")]
            pcts = ("told_after_correction", "told_after_edit", "one_word", "whole_words", "says_edit", "says_correction")
            keys8 = all(d_all[k] == 100.0 for k in pcts) and min(counts) > 0 \
                and (d_make["says_edit"], d_make["says_correction"], d_make["told_after_edit"]) == (0.0, 100.0, 100.0) \
                and (d_make["says_edit_new"], d_make["says_edit_old"], d_all["says_edit_new"]) == (0.0, 0.0, 100.0) \
                and (d_one["one_word"], d_one["whole_words"]) == (0.0, 100.0) \
                and d_no["says_edit"] == 100.0 and d_no["says_correction"] < 100.0 and d_no["told_after_correction"] == 100.0
            run("toyW", "CF", 1, "cpu", 0.125, 120_000, plan, own=0.005)
            rw = json.loads((v1.OUT / "toyW" / "CF_s1.json").read_text())
            v1.unpoint()
            digest("toyW")
            pkw = peek("toyW", "CF", 1, "cpu")
            dgw = (v1.OUT / "toyW" / "digest.txt").read_text()
            try:
                set_world("toyW", 1)
                refused = False
            except AssertionError:
                refused = True
            good8 = keys8 and rw["world"] == 2 and world_of("toyW") == 2 and world_of("toyA") == 1 and refused \
                and len(rw["sample"]) == len(SAMPLE2) == len(SAMPLE2_WANT) and "told_after_edit" in rw["fresh"]["draw"] \
                and "desk_world2.py's text" in dgw and "the wider picture world:" in dgw and "sixteen pictures" in dgw \
                and "a correction of the whole picture or a change of one word" in dgw \
                and not any(dw2.words(q) in wtext for q in dw2.HELD) \
                and "Make it" in wtext and " tiny " in wtext and " medium " in wtext \
                and rw["reopened"]["same"] == rw["reopened"]["lines"] == len(SAMPLE2) - HALF and pkw["sample"] == rw["sample"]
            note8 = (f"{rw['numbers']:,} numbers; on 320,000 characters of test text {counts[1]} drawings after a change of one "
                     f"word, {counts[0]} after a correction, {counts[2]} questions about one word, {counts[4]} held-back "
                     f"pictures drawn from memory, {counts[5]} changes of one word that make a held-back picture")
            use_world(1)
            # picture world 3: the picture said before it is drawn from memory
            set_world("toyX", 3)
            use_world(world_of("toyX"))
            sx = Stream(3, 0, 8, 256)
            xtext = "".join(dw.decode(np.concatenate([g[b] for g in [sx.next()[0] for _ in range(40)]]).astype(np.uint8))
                            for b in range(1))
            run("toyX", "CF", 1, "cpu", 0.125, 120_000, plan, own=0.005)
            rx = json.loads((v1.OUT / "toyX" / "CF_s1.json").read_text())
            v1.unpoint()
            digest("toyX")
            dgx = (v1.OUT / "toyX" / "digest.txt").read_text()
            draws3 = [w for q, w in zip(SAMPLE2, SAMPLE3_WANT) if q == "Draw my picture."]
            good8 = good8 and rx["world"] == 3 and world_of("toyX") == 3 and len(rx["sample"]) == len(SAMPLE2) \
                and "desk_world3.py's text" in dgx and "said before it is drawn from memory" in dgx \
                and len(draws3) == 3 and all(w.startswith("Your picture is a ") and pen_steps(w) for w in draws3) \
                and [pen_steps(w) for w in draws3] == [w for q, w in zip(SAMPLE2, SAMPLE2_WANT) if q == "Draw my picture."] \
                and [w for q, w in zip(SAMPLE2, SAMPLE3_WANT) if q != "Draw my picture."] \
                == [w for q, w in zip(SAMPLE2, SAMPLE2_WANT) if q != "Draw my picture."] \
                and pen_steps("I don't know.") == "" and pen_steps("666888") == "666888" \
                and rx["reopened"]["same"] == rx["reopened"]["lines"] and "Your picture is a " in xtext
            note8 += "; picture world 3 runs end to end too"
            use_world(1)
            # picture world 4: legs said before they are drawn, and paths; world 5: the legs without the paths
            set_world("toyY", 4)
            use_world(world_of("toyY"))
            run("toyY", "CF", 1, "cpu", 0.125, 120_000, plan, own=0.005)
            ry = json.loads((v1.OUT / "toyY" / "CF_s1.json").read_text())
            v1.unpoint()
            digest("toyY")
            dgy, dy = (v1.OUT / "toyY" / "digest.txt").read_text(), ry["fresh"]["draw"]
            legs_of = lambda w: "".join("ruld"["6842".index(c)] for i, c in enumerate(pen_steps(w))  # noqa: E731
                                        if i == 0 or pen_steps(w)[i - 1] != c)
            draws4 = [(q, w) for q, w in zip(SAMPLE4, SAMPLE4_WANT) if q.startswith(("Draw", "Please draw"))]
            draws5 = [(q, w) for q, w in zip(SAMPLE2, SAMPLE5_WANT) if q.startswith(("Draw", "Please draw"))]
            good8 = good8 and ry["world"] == 4 and world_of("toyY") == 4 and len(ry["sample"]) == len(SAMPLE4) == len(SAMPLE2) + 1 \
                and "desk_world4.py's text" in dgy and "a path named by its legs" in dgy and "paths (a drawing asked for by its legs)" in dgy \
                and len(draws4) == 5 and all(pen_steps(w) and w.endswith(f"{legs_of(w)}: {pen_steps(w)}") for _, w in draws4 + draws5) \
                and dict(draws4)["Draw a small path going up, right, up, left."] == "urul: 888666888444" \
                and dict(draws4)["Draw a medium right hook going left."] == "lur: 444488886666" \
                and [w for q, w in draws4 if q == "Draw my picture."][-1] == "Your picture is a tiny zigzag going down: drdr: 22662266" \
                and [w for _, w in draws5] == [w for q, w in draws4 if "path" not in q] \
                and [w for q, w in zip(SAMPLE2, SAMPLE5_WANT) if not q.startswith("Draw")] \
                == [w for q, w in zip(SAMPLE2, SAMPLE2_WANT) if not q.startswith("Draw")] \
                and dy["n_path"] > 0 and dy["n_outright"] > 0 \
                and all(k in dy for k in ("path", "path_old", "path_new_size", "path_of_held", "path_never", "n_path_never")) \
                and ry["reopened"]["same"] == ry["reopened"]["lines"] and "path" not in rx["fresh"]["draw"]
            note8 += f"; picture world 4 too, with {dy['n_path']} paths and {dy['n_outright']} named shapes asked outright in its test text"
            use_world(1)
            # picture world 6: its base world (BASE6) with six new kinds of turn, each scored apart
            set_world("toyZ", 6)
            use_world(world_of("toyZ"))
            run("toyZ", "CF", 1, "cpu", 0.125, 120_000, plan, own=0.005)
            rz = json.loads((v1.OUT / "toyZ" / "CF_s1.json").read_text())
            v1.unpoint()
            digest("toyZ")
            dgz, dz = (v1.OUT / "toyZ" / "digest.txt").read_text(), rz["fresh"]["draw"]
            want6, base6 = dict(zip(SAMPLE6, SAMPLE6_WANT)), _WIDE[BASE6]
            good8 = good8 and rz["world"] == 6 and world_of("toyZ") == 6 and len(rz["sample"]) == len(SAMPLE6) == len(base6[1]) + 8 \
                and "desk_world6.py's text" in dgz and "the new kinds of turn" in dgz and "six new kinds" in dgz \
                and want6["What did you draw?"] == ("I drew a small path going up, right, up, left." if dw6.PATHS else
                                                    "I drew a medium right hook going left.") \
                and want6["What is this: 666888?"] == ("ru: a small left corner going right." if dw6.SAY_LEGS else
                                                       "A small left corner going right.") \
                and want6["What do you know about me?"] == "Your dog's name is Rex and your favourite colour is red." \
                and want6["Who is in the kitchen?"] == "Ben is in the kitchen." \
                and want6["Do I have more than three apples?"] == "You have five apples, so yes." \
                and [w for q, w in zip(SAMPLE6, SAMPLE6_WANT) if q in base6[1]] == base6[2] \
                and min(dz[k] for k in ("n_see", "n_drew", "n_sum", "n_who", "n_more", "n_choose", "n_new_kinds")) > 0 \
                and (dz.get("n_path", 0) > 0) == bool(dw6.PATHS) and dz["n_outright"] > 0 and "see" not in ry["fresh"]["draw"] \
                and rz["reopened"]["same"] == rz["reopened"]["lines"] == len(SAMPLE6) - HALF
            note8 += (f"; picture world 6 too, with {dz['n_new_kinds']} turns of its six new kinds in its test text "
                      f"({dz['n_see']} steps shown, {dz['n_drew']} of what it drew, {dz['n_sum']} of what it was told, "
                      f"{dz['n_who']} of who is in a room, {dz['n_more']} counts against a number, {dz['n_choose']} "
                      "pictures of its own choosing)")
            use_world(1)
            # picture worlds 7 and 8: world 6 with the picture's three new kinds alone, and with the talk's three alone
            for toy, n_, sample, want, there, gone in (
                    ("toyP", 7, SAMPLE7, SAMPLE7_WANT, ("see", "drew", "choose"), ("sum", "who", "more")),
                    ("toyT", 8, SAMPLE8, SAMPLE8_WANT, ("sum", "who", "more"), ("see", "drew", "choose"))):
                set_world(toy, n_)
                use_world(world_of(toy))
                run(toy, "CF", 1, "cpu", 0.125, 120_000, plan, own=0.005)
                rs_ = json.loads((v1.OUT / toy / "CF_s1.json").read_text())
                v1.unpoint()
                digest(toy)
                dgs, ds = (v1.OUT / toy / "digest.txt").read_text(), rs_["fresh"]["draw"]
                new_line = next(ln for ln in dgs.split("\n") if "the new kinds of turn (" in ln)
                good8 = good8 and rs_["world"] == n_ and world_of(toy) == n_ and len(rs_["sample"]) == len(sample) \
                    and f"desk_world{n_}.py's text" in dgs and "three new kinds" in dgs and "None" not in new_line \
                    and min(ds["n_" + k] for k in there) > 0 and all(ds["n_" + k] == 0 and ds[k] is None for k in gone) \
                    and [w for q, w in zip(sample, want) if q in base6[1]] == base6[2] \
                    and all(w == want6[q] for q, w in zip(sample, want) if q not in base6[1]) \
                    and len(sample) - len(base6[1]) == (2 if n_ == 7 else 6) \
                    and rs_["reopened"]["same"] == rs_["reopened"]["lines"] == len(sample) - HALF
                note8 += (f"; picture world {n_} too, with {ds['n_new_kinds']} turns of its three new kinds ("
                          + ", ".join(f"{ds['n_' + k]} {k}" for k in there) + ") and none of the other three")
                use_world(1)
            # picture world 9: things shown, clean and real, and its own drawing of a thing shown
            set_world("toyR", 9)
            use_world(world_of("toyR"))
            run("toyR", "CF", 1, "cpu", 0.125, 120_000, plan, own=0.005)
            rr = json.loads((v1.OUT / "toyR" / "CF_s1.json").read_text())
            v1.unpoint()
            digest("toyR")
            dgr, d9 = (v1.OUT / "toyR" / "digest.txt").read_text(), rr["fresh"]["draw"]
            want9 = dict(zip(SAMPLE9, SAMPLE9_WANT))
            good8 = good8 and rr["world"] == 9 and world_of("toyR") == 9 and len(rr["sample"]) == len(SAMPLE9) == len(base6[1]) + 3 \
                and "desk_world9.py's text" in dgr and "a real thing shown, called real and named" in dgr \
                and want9["What is this: 666888?"] == "ru: a small left corner going right." \
                and want9["What is this: 68626888?"] == "ru: a real small left corner going right." \
                and want9["Draw this: 68626888."] == "ru: 666888" and pen_steps(want9["Draw this: 68626888."]) == "666888" \
                and [w for q, w in zip(SAMPLE9, SAMPLE9_WANT) if q in base6[1]] == base6[2] \
                and min(d9[k] for k in ("n_see_clean", "n_see_real", "n_own", "n_own_real")) > 0 \
                and d9["n_see"] == d9["n_see_clean"] + d9["n_see_real"] and d9["n_new_kinds"] == d9["n_see"] + d9["n_own"] \
                and all(d9["n_" + k] == 0 for k in ("drew", "sum", "who", "more", "choose")) and "own" not in dz \
                and rr["reopened"]["same"] == rr["reopened"]["lines"] == len(SAMPLE9) - HALF
            note8 += (f"; picture world 9 too, with {d9['n_see_clean']} drawings and {d9['n_see_real']} real things shown "
                      f"and {d9['n_own']} drawings of its own of a thing shown ({d9['n_own_real']} of real things)")
            use_world(1)
            # picture world 10: world 9 with half as many of its turns, scored and its session typed as world 9's
            set_world("toyS", 10)
            use_world(world_of("toyS"))
            run("toyS", "CF", 1, "cpu", 0.125, 120_000, plan, own=0.005)
            rq = json.loads((v1.OUT / "toyS" / "CF_s1.json").read_text())
            v1.unpoint()
            digest("toyS")
            dgq, d10 = (v1.OUT / "toyS" / "digest.txt").read_text(), rq["fresh"]["draw"]
            good8 = good8 and rq["world"] == 10 and world_of("toyS") == 10 and SAMPLE10_WANT == SAMPLE9_WANT \
                and len(rq["sample"]) == len(SAMPLE9) and "desk_world10.py's text" in dgq \
                and "about one turn in twenty shows steps" in dgq and "a real thing shown, called real and named" in dgq \
                and min(d10[k] for k in ("n_see_clean", "n_see_real", "n_own", "n_own_real")) > 0 \
                and d10["n_see"] == d10["n_see_clean"] + d10["n_see_real"] and d10["n_new_kinds"] == d10["n_see"] + d10["n_own"] \
                and 0.35 * d9["n_new_kinds"] < d10["n_new_kinds"] < 0.7 * d9["n_new_kinds"] \
                and all(d10["n_" + k] == 0 for k in ("drew", "sum", "who", "more", "choose")) \
                and rq["reopened"]["same"] == rq["reopened"]["lines"] == len(SAMPLE9) - HALF
            note8 += f"; picture world 10 too, with {d10['n_new_kinds']} such turns where world 9 has {d9['n_new_kinds']}"
            use_world(1)
            torch.set_num_threads(threads)
        finally:
            v1.OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS = keep
            v1.unpoint()
            use_world(1)
    tell("3. toy runs go end to end in two stages: the plan's stages, or next_stage.txt's for the second; the tests, the "
         "files, the digest with the bar, circuit_v1.load opens the result, and a peek at the saved place reads what the "
         "run's own test reads", good3, note3)
    tell("4. a run stopped at update 150 and started again ends with the same numbers, to the bit, as one never stopped",
         good4, note4)
    tell("5. closed and opened again from files, a toy network gives the same replies as when typed straight on", good5)
    tell("6. an arm with links that remember (CFH) goes the same way: end to end with the wiped and cut tests, opened "
         "again the same, and (on one processor thread) a run stopped and started again ends with the same numbers to the "
         "bit, links and all",
         good6, note6)
    tell("7. an arm with links that loop (CFB) goes the same way: end to end with the loop cut and the reset held shut, "
         "opened again the same, the bank's last outputs in its saved place, and a run stopped and started again ends "
         "with the same numbers to the bit; with --new the loop's and the reset line's numbers step at their own rate, "
         "a place saved that way is not carried on without it, and a state is saved as its own numbers and no more",
         good7, note7)
    tell("8. a set of picture world 2 (desk_world2.py) practises and is tested on that text: no held-back picture in its "
         "practice, the drawings scored apart after a correction and after a change of one word, questions about one "
         "word scored apart, its own sample session closed and opened again, its digest; a set keeps its world, and "
         "world 1 is untouched; a set of picture world 3 (desk_world3.py) does the same with the picture said before "
         "it is drawn from memory, and only those replies differ; a set of picture world 4 (desk_world4.py) does the "
         "same with a drawing's legs said before its steps and with paths scored apart from named shapes, and world "
         "5's sample session is world 4's without the path; a set of picture world 6 (desk_world6.py) does the same "
         "with its six new kinds of turn scored apart, and the lines its sample session shares with its base world's "
         "have that world's replies; sets of picture worlds 7 and 8 (desk_world7.py, desk_world8.py) do the same with "
         "the picture's three new kinds alone and the talk's three alone; a set of picture world 9 (desk_world9.py) "
         "does the same with drawings and real things shown and its own drawing of a thing shown, scored apart; a set "
         "of picture world 10 (desk_world10.py) is world 9's with about half as many of those turns",
         good8 and v1.dw is _WORLD1["dw"] and v1.SAMPLE is _WORLD1["sample"][0], note8)
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "rates", "all", "digest", "say", "peek"])
    ap.add_argument("lines", nargs="*")
    ap.add_argument("--set", default="run1")
    ap.add_argument("--arm", choices=ARMS, default="CH")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--lr", type=float, default=None, help="the circuit's starting rate")
    ap.add_argument("--own", type=float, default=None, help="arms CF and CFH: the starting rate of the bank's own numbers")
    ap.add_argument("--new", type=float, default=None,
                    help="arms CFB, CFL, CFR: the starting rate of the loop cells' and the reset line's numbers (circuit_lang7r.py's "
                         "0.002); without it they step with the rest of the bank's own")
    ap.add_argument("--lrs", default="0.05,0.125,0.3125", help="rates: the rates to try (the bank's own, for CF and CFH)")
    ap.add_argument("--numbers", type=int, default=5_000_000)
    ap.add_argument("--plan", default="6000x64x256")
    ap.add_argument("--tag", default="")
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--place", action="store_true", help="say: type to the run's saved place, not its finished network")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--world", type=int, choices=sorted(WORLDS), default=None,
                    help="the picture world of a new set: 1 desk_world.py (the default), 2 to 6 desk_world2.py to "
                         "desk_world6.py; a set keeps its own")
    a = ap.parse_args()
    if a.cmd != "check":
        if a.cmd in ("run", "rates", "all"):
            set_world(a.set, a.world or world_of(a.set))
        use_world(world_of(a.set))
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    plan = parse_plan(a.plan)
    common = ["--set", a.set, "--arm", a.arm, "--numbers", str(a.numbers), "--plan", a.plan] + (["--cpu"] if a.cpu else [])
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        print(f"{time.strftime('%H:%M:%S')} v1 set {a.set}: arm {a.arm}, seed {a.seed}, {a.numbers:,} numbers asked, plan "
              f"{a.plan}, lr {a.lr}, picture world {WORLD}", flush=True)
        run(a.set, a.arm, a.seed, dev, a.lr, a.numbers, plan, a.tag, a.stop, a.own, a.new)
    elif a.cmd == "rates":
        banked = a.arm in BANKED                             # for an arm with links the rates tried are the bank's own
        launch([(f"rate{a.arm}_s{PILOT_SEED}_lr{float(lr):g}",
                 ["run", "--seed", str(PILOT_SEED), "--tag", "rate", "--stop", str(a.stop or PILOT_STOP)]
                 + (["--lr", str(a.lr), "--own", lr] if banked else ["--lr", lr]) + common)
                for lr in a.lrs.split(",")], a.set)
        v1.digest(a.set)
    elif a.cmd == "all":
        bad = launch([(f"{a.arm}_s{s}", ["run", "--seed", s, "--lr", str(a.lr)] + (["--own", str(a.own)] if a.own else [])
                       + (["--new", str(a.new)] if a.new else []) + common) for s in a.seeds.split(",")], a.set)
        digest(a.set)
        sys.exit(1 if bad else 0)
    elif a.cmd == "digest":
        digest(a.set)
    elif a.cmd == "peek":
        for s_ in a.seeds.split(","):
            if place_path(a.set, a.arm, int(s_)).exists():
                peek(a.set, a.arm, int(s_), dev)
    else:
        if a.place:
            ck = torch.load(place_path(a.set, a.arm, a.seed), map_location="cpu", weights_only=False)
            v1.point(ck["numbers"], 256)
            arm = make_arm(a.arm, a.seed, "cpu", target=ck["numbers"])
            arm.net.load_state_dict(ck["net"])
            print(f"(the place saved at update {ck['update']:,} of {sum(p[0] for p in ck['plan']):,})")
        else:
            arm = load(a.set, a.arm, a.seed)
        for q, said in zip(a.lines, cl.say(arm, a.lines)):
            print(f"you:     {q}\ncircuit: {said}")
            if pen_steps(said):
                print("\n".join("           " + row for row in dw.sketch(pen_steps(said))))


if __name__ == "__main__":
    main()
