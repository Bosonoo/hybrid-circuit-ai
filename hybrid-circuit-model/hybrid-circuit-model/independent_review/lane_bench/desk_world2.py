"""v1's text with a wider picture thread (16 December 2026). Written by Claude (an AI assistant made by Anthropic).
Pass marks of its first runs: pass_marks_v1_pilot2.txt.

WHY. v1 run 2 (pass_marks_v1_run2.txt, NOTE 3) draws every picture it practised and fails on the eight that
desk_world.py holds back: it has not learned to put a size, a shape and a direction together that it met only
apart, least of all through its memory. Every held-back picture there differs from a practised one in its size
alone, and there are only two sizes, so learning each picture's steps whole was as good as learning what a size
does. This text makes putting together the easier thing to learn, in three ways:
  1. FOUR SIZES (tiny 2, small 3, medium 4, big 6 steps a leg) where there were two: 128 pictures, 16 held back.
     A shape going a way is now met at three or four leg lengths.
  2. THE PICTURE CAN BE CHANGED ONE WORD AT A TIME: "Make it big." "Make it go left." "Make it a zigzag." The
     reply says the whole picture as it now is, so the size, the shape and the direction have to be kept apart
     to be said (and drawn) together again.
  3. IT CAN BE ASKED ABOUT ONE WORD AT A TIME: "How big is my picture?" "What shape is my picture?" "Which way
     does my picture go?"
Everything else is desk_world.py's, which is talk_world.py's with a picture: the same characters (65 symbols), the
same turns of every other thread, the same pen steps (6 right, 8 up, 4 left, 2 down), the same eight shapes.

Held back: 16 of the 128 pictures: one shape for each size going each way, which makes two a shape (desk_world.py
holds its eight back the same way). Practice readers never meet one, in any kind of turn, and never reach one by a
change of one word either; test readers do. Every pair of words of a held-back picture is practised in other
pictures: its size with its shape going three other ways, its shape and way at three other sizes, its size and
way with seven other shapes.

A reply's row has one more column than desk_world's, of flags added together: 1 if the picture's last change was of
one word, 2 if the question is about one word, 4 if the turn changes the picture into a held-back one.

SAY_FIRST (16 December, later the same day; pass_marks_v1_pilot4.txt). With this switch on, the reply to "Draw my
picture." says the picture before it draws it: "Your picture is a big left square going right: 666666888888444444
222222" (one line). Drawing from memory is then drawing a picture just said. The switch is off in this module, so
its text is what pilots 2 and 3 were taught, to the character; desk_world3.py is this module with the switch on.

SAY_LEGS and PATHS (16 December, later again; pass_marks_v1_pilot5.txt). Both are off in this module.
  SAY_LEGS: every drawing says its legs before it draws them, a letter a leg (r right, u up, l left, d down):
  "ruld: 666666888888444444222222". The legs depend on the shape and the way and not on the size, so they are
  practised at every size; the steps then follow legs just said. A pen still takes what follows the last colon,
  and every 6, 8, 4 or 2 in the text is still a pen step.
  PATHS: half the drawings asked for outright are of a path, named by its legs and not by a shape: "Draw a big
  path going right, up, left." is answered "rul: 666666888888444444". A path has one to five legs, each a quarter
  turn from the one before: 124 runs of legs, 32 of them the eight shapes going their four ways. Held back from
  practice: the sixteen held-back pictures asked for as paths; 15 runs of legs at every size; and one size of 39
  other runs. Three more flags in a reply's last column: 8 the request is for a path, 16 its legs are never
  practised at any size, 32 it is one of the sixteen held-back pictures.
desk_world4.py is this module with SAY_FIRST, SAY_LEGS and PATHS on; desk_world5.py with SAY_FIRST and SAY_LEGS.

usage (from lane_bench/):
  python -I -B -u desk_world2.py check
  python -I -B -u desk_world2.py show [--seed 1] [--sessions 2]
"""
import argparse
import itertools
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import desk_world as dw1  # noqa: E402
import talk_world as tw  # noqa: E402

STEPS, CHARS, V, _TABLE = dw1.STEPS, dw1.CHARS, dw1.V, dw1._TABLE
SHAPES, WAYS = dw1.SHAPES, dw1.WAYS
SIZES = (("tiny", 2), ("small", 3), ("medium", 4), ("big", 6))   # steps a leg
PICTURES = tuple((s, k, w) for s in range(len(SIZES)) for k in range(len(SHAPES)) for w in range(len(WAYS)))
HELD = frozenset((s, (2 * s + w) % len(SHAPES), w) for s in range(len(SIZES)) for w in range(len(WAYS)))
PRACTISED = tuple(p for p in PICTURES if p not in HELD)
PRACTICE_FROM = dw1.PRACTICE_FROM
IDK = tw.IDK
KINDS, SKILLS, TURNS = dw1.KINDS, dw1.SKILLS, dw1.TURNS
P_PICTURE, P_OUTRIGHT, P_ASK_PIC, P_DRAW_IT = dw1.P_PICTURE, dw1.P_OUTRIGHT, dw1.P_ASK_PIC, dw1.P_DRAW_IT
P_EDIT, P_ONE_WORD = 0.6, 0.5                                # a change is of one word; a question in words is about one word
PRACTICE_TURNS, LONG_TURNS = tw.PRACTICE_TURNS, tw.LONG_TURNS
EDITED, ONE_WORD, TO_HELD = 1, 2, 4                          # the last column's flags
SAY_FIRST = False                                            # "Draw my picture." is answered with the picture's words, then its steps
SAY_LEGS = False                                             # every drawing says its legs first, a letter a leg
PATHS = False                                                # a drawing can be asked for outright as a path, named by its legs
P_PATH, MAX_LEGS, LETTERS = 0.5, 5, "ruld"                   # the paths' share of outright requests; heading h's letter
PATH, PATH_NEVER, PATH_OF_HELD = 8, 16, 32                   # more of the last column's flags
points, sketch, encode, decode = dw1.points, dw1.sketch, dw1.encode, dw1.decode
EDIT = (("Make my picture {v}.", "Make it {v}."), ("Make my picture a {v}.", "Make it a {v}."),
        ("Make my picture go {v}.", "Make it go {v}."))     # by the word changed: size, shape, way
ASK_ONE = ("How big is my picture?", "What shape is my picture?", "Which way does my picture go?")
SAY_ONE = ("Your picture is {v}.", "Your picture is a {v}.", "Your picture goes {v}.")


def words(p):
    s, k, w = p
    return f"a {SIZES[s][0]} {SHAPES[k][0]} going {WAYS[w]}"


def heads_of(p):
    """A picture's legs as headings (0 right, 1 up, 2 left, 3 down)."""
    return tuple((h + p[2]) % 4 for h in SHAPES[p[1]][1])


def drawn(n, heads):
    """The reply that draws legs of n steps along these headings: the steps; with SAY_LEGS, the legs' letters first."""
    return ("".join(LETTERS[h] for h in heads) + ": " if SAY_LEGS else "") + "".join(STEPS[h] * n for h in heads)


def draws(p):
    return drawn(SIZES[p[0]][1], heads_of(p))


def from_memory(p):
    """The reply to "Draw my picture.": the picture drawn; with SAY_FIRST, its words first."""
    return (f"Your picture is {words(p)}: " if SAY_FIRST else "") + draws(p)


def steps_of(reply):
    """The pen steps of a reply: all of it if it is a drawing, the part after ": " if it says the picture first,
    and nothing if it is not a drawing."""
    tail = reply.rsplit(": ", 1)[-1]
    return tail if tail and set(tail) <= set(STEPS) else ""


def word(p, i):
    """The picture's size, shape or way, as its word."""
    return (SIZES[p[0]][0], SHAPES[p[1]][0], WAYS[p[2]])[i]


def strokes(p):
    s, k, w = p
    return "".join(STEPS[(h + w) % 4] * SIZES[s][1] for h in SHAPES[k][1])


# ------------------------------------------------------------------------------------ paths (PATHS)
def _quarter_turns(k):
    """Every run of k headings in which each leg turns a quarter left or right from the one before."""
    runs = [(h,) for h in range(4)]
    for _ in range(k - 1):
        runs = [r_ + ((r_[-1] + d) % 4,) for r_ in runs for d in (1, 3)]
    return runs


BY_LEGS = {k: tuple(_quarter_turns(k)) for k in range(1, MAX_LEGS + 1)}
RUNS = tuple(hs for k in BY_LEGS for hs in BY_LEGS[k])        # 124 runs of legs
NAMED_RUNS = frozenset(heads_of((0, k, w)) for k in range(len(SHAPES)) for w in range(len(WAYS)))   # the 32 with a shape's name
UNNAMED = tuple(hs for hs in RUNS if hs not in NAMED_RUNS)
NEVER = frozenset(hs for i, hs in enumerate(UNNAMED) if i % 6 == 2)                 # runs of legs held back at every size
_SOME = [hs for i, hs in enumerate(UNNAMED) if i % 6 != 2]
HELD_SIZE = {hs: (j // 2) % len(SIZES) for j, hs in enumerate(_SOME) if j % 2 == 0}  # runs with one size held back
HELD_NAMED = frozenset((p[0], heads_of(p)) for p in HELD)                           # the held-back pictures, as (size, legs)


def path_held(s, heads):
    """(held back from practice, its flags) for the path of these legs at size s."""
    if heads in NEVER:
        return True, PATH_NEVER
    if (s, heads) in HELD_NAMED:
        return True, PATH_OF_HELD
    return HELD_SIZE.get(heads) == s, 0


def path_words(s, heads):
    return f"a {SIZES[s][0]} path going {', '.join(WAYS[h] for h in heads)}"


class Session(tw.Session):
    """talk_world's session with, in seven of ten, a picture: [picture, changes, turn of last telling or change],
    and whether its last change was of one word. `meta` holds, for each turn, (the reply turns on a held-back
    picture, the flags)."""

    def __init__(self, r, turns, practice=False):
        super().__init__(r, turns)
        self.practice = practice
        self.pool = PRACTISED if practice else PICTURES
        if r.random() < P_PICTURE:
            self.kinds.append("picture")
        self.pic, self.edited, self.meta, self._m = None, False, [], (0, 0)

    def add(self, q, a, skill, turn_kind, known=True, changes=0, gap=0):
        super().add(q, a, skill, turn_kind, known, changes, gap)
        self.meta.append(self._m)
        self._m = (0, 0)

    def items(self, kind):
        return [0] if kind == "picture" else super().items(kind)

    def record(self, kind, item):
        return self.pic if kind == "picture" else super().record(kind, item)

    def put(self, kind, item, rec):
        if kind == "picture":
            self.pic = rec
        else:
            super().put(kind, item, rec)

    def tell(self, kind, item):
        if kind != "picture":
            return super().tell(kind, item)
        p, t = self.pick(self.pool), len(self.out)
        q = self.pick(("My picture is {p}.", "I want {p}.")).format(p=words(p))
        self.add(q, f"Okay, your picture is {words(p)}.", "picture", "tell")
        self.pic, self.edited = [p, 0, t], False

    def change(self, kind, item):
        if kind != "picture":
            return super().change(kind, item)
        t, old = len(self.out), self.pic[0]
        if self.r.random() < P_EDIT:                         # one word changes; the reply says the whole picture
            i = int(self.r.random() * 3)
            n = (len(SIZES), len(SHAPES), len(WAYS))[i]
            cand = [old[:i] + (v,) + old[i + 1:] for v in range(n) if v != old[i]]
            cand = [c for c in cand if not (self.practice and c in HELD)]
            p = self.pick(cand)
            self._m = (0, EDITED | (TO_HELD if p in HELD else 0))
            self.add(self.pick(EDIT[i]).format(v=word(p, i)), f"Okay, your picture is {words(p)}.", "picture", "change")
            self.pic, self.edited = [p, self.pic[1] + 1, t], True
            return
        p = self.pick(self.pool)
        while p == old:
            p = self.pick(self.pool)
        q = self.pick(("No, my picture is {p}.", "Actually, I want {p}.")).format(p=words(p))
        self._m = (0, TO_HELD if p in HELD else 0)
        self.add(q, f"Okay, your picture is {words(p)}.", "picture", "change")
        self.pic, self.edited = [p, self.pic[1] + 1, t], False

    def ask(self, kind, item):
        if kind != "picture":
            return super().ask(kind, item)
        t, rec = len(self.out), self.pic
        draw = self.r.random() < P_DRAW_IT
        one = None if draw or self.r.random() >= P_ONE_WORD else int(self.r.random() * 3)
        q = "Draw my picture." if draw else ASK_ONE[one] if one is not None else \
            self.pick(("What is my picture?", "Which picture do I want?"))
        flags = (EDITED if rec and self.edited else 0) | (ONE_WORD if one is not None else 0)
        if not rec:
            self._m = (0, flags)
            self.add(q, IDK, "picture", "ask", False, 0, 0)
            return
        self._m = (int(rec[0] in HELD), flags)
        if draw:
            self.add(q, from_memory(rec[0]), "picture", "draw", True, rec[1], t - rec[2])
        elif one is not None:
            self.add(q, SAY_ONE[one].format(v=word(rec[0], one)), "picture", "ask", True, rec[1], t - rec[2])
        else:
            self.add(q, f"Your picture is {words(rec[0])}.", "picture", "ask", True, rec[1], t - rec[2])

    def extra(self):
        """A hook for a text built on this one (desk_world6.py): a turn of a kind this text does not have, added
        before the next turn is chosen. Returns whether it added one. Here it never does, and it uses no random
        number, so this text is unchanged by it."""
        return False

    def pick_path(self):
        """A path's size and legs: the number of legs first, then the legs, then the size; a practice reader
        draws again until the path is not a held-back one."""
        while True:
            hs = self.pick(BY_LEGS[1 + int(self.r.random() * MAX_LEGS)])
            s = int(self.r.random() * len(SIZES))
            if not (self.practice and path_held(s, hs)[0]):
                return s, hs

    def run(self):
        """desk_world.Session.run: talk_world's, with a picture asked for outright now and then, and the picture
        among the things a question can find not told."""
        r, pick = self.r, self.pick
        while len(self.out) < self.n_turns:
            if self.extra():                                 # a text built on this one adds its own kinds of turn here
                continue
            u = r.random()
            if u < tw.P_FILL:
                q, a = pick(tw.FILL)
                self.add(q, a, "fill", "fill")
                continue
            if r.random() < P_OUTRIGHT:
                if PATHS and r.random() < P_PATH:
                    s, hs = self.pick_path()
                    held, flags = path_held(s, hs)
                    self._m = (int(held), PATH | flags)
                    self.add(pick(("Draw {p}.", "Please draw {p}.")).format(p=path_words(s, hs)), drawn(SIZES[s][1], hs),
                             "draw", "draw")
                    continue
                p = pick(self.pool)
                self._m = (int(p in HELD), 0)
                self.add(pick(("Draw {p}.", "Please draw {p}.")).format(p=words(p)), draws(p), "draw", "draw")
                continue
            told = [(k, i) for k in self.kinds for i in self.items(k) if self.record(k, i)]
            if u < tw.P_FILL + tw.P_ASK:
                if told and r.random() >= tw.P_UNTOLD:
                    if self.pic and r.random() < P_ASK_PIC:  # the picture is asked about more often than its share
                        self.ask("picture", 0)
                    else:
                        self.ask(*pick(told))
                else:                                        # something this session has not told, of any kind
                    kind = pick(KINDS)
                    cand = {"fact": tw.SLOT_NAMES, "place": tw.NAMES, "count": range(len(tw.THINGS)), "cups": [0],
                            "light": [0], "picture": [0]}[kind]
                    untold = [i for i in cand if not self.record(kind, i)]
                    if untold:
                        self.ask(kind, pick(untold))
                continue
            fresh = [(k, i) for k in self.kinds for i in self.items(k) if not self.record(k, i)]
            if told and (not fresh or r.random() < tw.P_CHANGE):
                self.change(*pick(told))
            else:
                self.tell(*pick(fresh))
        return self.out


def novel(q):
    """Whether a line names one of the held-back pictures, or asks for a held-back path."""
    m = _PATH.fullmatch(q) if PATHS else None
    return any(words(p) in q for p in HELD) or bool(m and path_held(
        [n for n, _ in SIZES].index(m[1]), tuple(WAYS.index(d) for d in m[2].split(", ")))[0])


def reader(seed, n_chars, turns=PRACTICE_TURNS, spans=False):
    """desk_world.reader for this text. A reader numbered PRACTICE_FROM or higher is a practice reader and never
    meets a held-back picture. With spans=True also the replies: rows of desk_world's nine columns (first
    character, one past the reply's closing newline, skill, kind of turn, known, changes, gap in turns, session,
    the picture is a held-back one) and a tenth: the flags EDITED, ONE_WORD and TO_HELD added together."""
    r = random.Random(seed)
    lo, hi = turns
    parts, rows, n, s = [], [], 0, 0
    while n < n_chars:
        sess = Session(r, lo + int(r.random() * (hi - lo + 1)), practice=seed >= PRACTICE_FROM)
        out = sess.run()
        for (q, a, skill, tk, known, changes, gap), (new, flags) in zip(out, sess.meta):
            head = f"Q: {q}\nA: "
            start = n + len(head)
            end = start + len(a) + 1
            parts.append(head + a + "\n")
            n = end
            if spans and end <= n_chars:
                rows.append((start, end, SKILLS.index(skill), TURNS.index(tk), int(known), changes, gap, s, new, flags))
        parts.append("\n")
        n += 1
        s += 1
    ids = encode("".join(parts))[:n_chars]
    return (ids, np.array(rows, dtype=np.int64).reshape(-1, 10)) if spans else ids


def readers(seed, B, n_chars, turns=PRACTICE_TURNS, spans=False):
    """B readers' texts as one (B, n_chars) array; with spans=True also a list of B span arrays."""
    got = [reader(seed * 100003 + b, n_chars, turns, spans) for b in range(B)]
    if spans:
        return np.stack([g[0] for g in got]), [g[1] for g in got]
    return np.stack(got)


# ------------------------------------------------------------------------------------ an independent reading
_SIZE, _WAY = "tiny|small|medium|big", "right|up|left|down"
_SHAPE = "line|left corner|right corner|left hook|right hook|left square|right square|zigzag"
_PIC = re.compile(rf"a ({_SIZE}) ({_SHAPE}) going ({_WAY})")
_LEGS = {"line": "0", "left corner": "01", "right corner": "03", "left hook": "012", "right hook": "032",
         "left square": "0123", "right square": "0321", "zigzag": "0101"}
_LONG = {"tiny": 2, "small": 3, "medium": 4, "big": 6}
_ONE = ((re.compile(rf"Make (?:my picture|it) ({_SIZE})\."), 0), (re.compile(rf"Make (?:my picture|it) a ({_SHAPE})\."), 1),
        (re.compile(rf"Make (?:my picture|it) go ({_WAY})\."), 2))


_PATH = re.compile(rf"(?:Please draw|Draw) a ({_SIZE}) path going ((?:{_WAY})(?:, (?:{_WAY}))*)\.")
_LEG = {"right": ("r", "6"), "up": ("u", "8"), "left": ("l", "4"), "down": ("d", "2")}


def _steps(pic):
    """A picture's pen steps worked out from its three words, apart from strokes()."""
    n, turn = _LONG[pic[0]], "right up left down".split().index(pic[2])
    return "".join("6842"[(int(h) + turn) % 4] * n for h in _LEGS[pic[1]])


def _legs_drawn(n, ways):
    """What draws legs of n steps going these ways (their words), apart from drawn()."""
    return ("".join(_LEG[w][0] for w in ways) + ": " if SAY_LEGS else "") + "".join(_LEG[w][1] * n for w in ways)


def _draws(pic):
    """What draws a picture, worked out from its three words, apart from draws()."""
    turn = "right up left down".split().index(pic[2])
    return _legs_drawn(_LONG[pic[0]], ["right up left down".split()[(int(h) + turn) % 4] for h in _LEGS[pic[1]]])


def _said(pic):
    return f"a {pic[0]} {pic[1]} going {pic[2]}"


def reread(text):
    """Work every reply out again from the questions alone, with patterns written apart from the generator: the
    picture's turns here, the rest by talk_world.reread on the session with the picture's turns taken out. Returns
    the list of (reply in the text, reply worked out) for every turn of every session."""
    out = []
    for sess in text.split("\n\n"):
        turns = re.findall(r"Q: (.*)\nA: (.*)", sess)
        pic, wants, rest = None, [], []
        for q, a in turns:
            m = _PIC.search(q)
            path = _PATH.fullmatch(q)
            one = next(((r_.fullmatch(q), i) for r_, i in _ONE if r_.fullmatch(q)), None)
            if m and re.fullmatch(r"(?:My picture is|I want|No, my picture is|Actually, I want) .*\.", q):
                pic = [m[1], m[2], m[3]]
                wants.append(f"Okay, your picture is {_said(pic)}.")
            elif one:
                pic[one[1]] = one[0][1]
                wants.append(f"Okay, your picture is {_said(pic)}.")
            elif path:
                wants.append(_legs_drawn(_LONG[path[1]], path[2].split(", ")))
            elif m and re.fullmatch(r"(?:Please draw|Draw) .*\.", q):
                wants.append(_draws([m[1], m[2], m[3]]))
            elif q == "Draw my picture.":
                wants.append((f"Your picture is {_said(pic)}: " if SAY_FIRST else "") + _draws(pic) if pic else IDK)
            elif q in ("What is my picture?", "Which picture do I want?"):
                wants.append(f"Your picture is {_said(pic)}." if pic else IDK)
            elif q == "How big is my picture?":
                wants.append(f"Your picture is {pic[0]}." if pic else IDK)
            elif q == "What shape is my picture?":
                wants.append(f"Your picture is a {pic[1]}." if pic else IDK)
            elif q == "Which way does my picture go?":
                wants.append(f"Your picture goes {pic[2]}." if pic else IDK)
            else:
                wants.append(None)
                rest.append((q, a))
        other = iter(tw.reread("".join(f"Q: {q}\nA: {a}\n" for q, a in rest))) if rest else iter(())
        for (q, a), w in zip(turns, wants):
            out.append((a, next(other)[1] if w is None else w))
    return out


def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    ids, sp = reader(11, 600_000, spans=True)
    text = decode(ids)
    say("1. every character is in desk_world's character set (65 symbols, none added), and the text is the same "
        "when made twice", int(ids.max()) < V - 1 and np.array_equal(ids, reader(11, 600_000)) and V == dw1.V == 65
        and CHARS == dw1.CHARS, f"{len(ids):,} characters")
    whole = text[:text.rindex("\n\n")]
    pairs = reread(whole)
    bad = [(a, w) for a, w in pairs if a != w]
    say("2. an independent reading of the questions alone gives every reply in the text: drawings, changes of one "
        "word and questions about one word included", pairs and not bad,
        f"{len(pairs):,} turns" + (f"; first mismatch {bad[0]}" if bad else ""))
    say("3. each recorded reply starts after 'A: ' and ends with its newline",
        all(text[a - 3:a] == "A: " and text[a:b].endswith("\n") and "\n" not in text[a:b - 1] for a, b, *_ in sp[:4000]))
    drawn = sp[sp[:, 3] == TURNS.index("draw")]
    mem, out_ = drawn[drawn[:, 2] == SKILLS.index("picture")], drawn[drawn[:, 2] == SKILLS.index("draw")]
    named_rows = lambda rows: rows[(rows[:, 3] == TURNS.index("draw")) & (rows[:, 2] == SKILLS.index("draw"))  # noqa: E731
                                   & (rows[:, 9] & PATH == 0)]

    def well_drawn(reply, memory):
        """A drawing as this text writes it: (with SAY_FIRST, from memory) the picture's words and a colon; (with
        SAY_LEGS) the letters of the steps' own legs and a colon; then steps in legs of one length."""
        steps = steps_of(reply)
        legs_ = [(d, len(list(g))) for d, g in itertools.groupby(steps)]
        head, said = ("".join(LETTERS[STEPS.index(d)] for d, _ in legs_) + ": " if SAY_LEGS else ""), ""
        if memory and SAY_FIRST:
            m_ = _PIC.search(reply)
            if not m_ or _steps(list(m_.groups())) != steps:
                return False
            said = f"Your picture is {m_[0]}: "
        return bool(steps) and reply == said + head + steps and len({n_ for _, n_ in legs_}) == 1

    all_steps = all(well_drawn(text[a:b - 1], False) for a, b, *_ in out_) and all(well_drawn(text[a:b - 1], True)
                                                                                   for a, b, *_ in mem)
    plain = sp[sp[:, 3] != TURNS.index("draw")]
    no_steps = not any(set(text[a:b - 1]) & set(STEPS) for a, b, *_ in plain[:6000])
    say("4. a drawing is pen steps in legs of one length and nothing else (with SAY_FIRST a drawing from memory has the "
        "picture's words and a colon first, and the steps are those words'; with SAY_LEGS the letters of the steps' "
        "own legs and a colon come before the steps), no other reply holds a pen step, and drawings come both from "
        "what was told and from being asked outright", all_steps and no_steps and len(mem) > 200 and len(out_) > 200,
        f"{len(mem):,} drawn from what was told, {len(out_):,} asked outright, of {len(sp):,} turns")
    lens = sorted({len(strokes(p)) for p in PICTURES})
    said = lambda p: [word(p, 0), word(p, 1), word(p, 2)]  # noqa: E731
    shapes_ok = len(PICTURES) == 128 and len({strokes(p) for p in PICTURES}) == 128 \
        and all(_steps(said(p)) == strokes(p) and _PIC.search(words(p)) for p in PICTURES)
    old_same = all(strokes((s + 1 if s == 0 else 3, k, w)) == dw1.strokes((s, k, w)) and
                   words((s + 1 if s == 0 else 3, k, w)) == dw1.words((s, k, w)) for (s, k, w) in dw1.PICTURES)
    say("5. the 128 pictures are 128 different runs of steps, the two ways of working them out agree, and the small "
        "and big pictures are desk_world's own, word for word and step for step", shapes_ok and old_same,
        f"{lens[0]} to {lens[-1]} steps")
    pair = lambda p, i, j: (p[i], p[j])  # noqa: E731
    each = all(any(pair(q, i, j) == pair(p, i, j) for q in PRACTISED) for p in HELD for i, j in ((0, 1), (1, 2), (0, 2)))
    spread = [sum(p[0] == s for p in HELD) for s in range(4)], [sum(p[1] == k for p in HELD) for k in range(8)], \
        [sum(p[2] == w for p in HELD) for w in range(4)]
    ids_p, sp_p = reader(PRACTICE_FROM + 5, 600_000, spans=True)
    text_p = decode(ids_p)
    whole_p = text_p[:text_p.rindex("\n\n")]
    held_said = [_said(said(p)) for p in HELD]
    in_practice = sum(text_p.count(w) for w in held_said)
    in_test = sum(text.count(w) for w in held_said)
    drew_p = {steps_of(text_p[a:b - 1]) for a, b, *_ in sp_p[sp_p[:, 3] == TURNS.index("draw")]}
    ok_p = not [1 for a, w in reread(whole_p) if a != w]
    one_each = len({(p[0], p[2]) for p in HELD}) == 16 and all(len({q[0] for q in HELD if q[1] == k}) == 2
                                                               and len({q[2] for q in HELD if q[1] == k}) == 2 for k in range(8))
    say("6. sixteen pictures are held back: one shape for each size going each way, two a shape (of different sizes "
        "and ways); every pair of a held-back picture's words is practised in other pictures; practice readers never "
        "meet one, in words, as a drawing or by a change of one word, and test readers do", len(HELD) == 16
        and spread == ([4] * 4, [2] * 8, [4] * 4) and one_each and each
        and in_practice == 0 and in_test > 60 and not (drew_p & {strokes(p) for p in HELD}) and int(sp_p[:, 8].sum()) == 0
        and int(sp[:, 8].sum()) > 40 and ok_p,
        f"{in_test} namings in the test text; {int(sp[:, 8].sum())} test replies turn on a held-back picture")
    pic_rows = sp[sp[:, 2] == SKILLS.index("picture")]
    edits = pic_rows[(pic_rows[:, 3] == TURNS.index("change")) & (pic_rows[:, 9] & EDITED > 0)]
    whole_ch = pic_rows[(pic_rows[:, 3] == TURNS.index("change")) & (pic_rows[:, 9] & EDITED == 0)]
    ones = pic_rows[(pic_rows[:, 3] == TURNS.index("ask")) & (pic_rows[:, 9] & ONE_WORD > 0)]
    after_edit = mem[mem[:, 9] & EDITED > 0]
    after_whole = mem[(mem[:, 5] > 0) & (mem[:, 9] & EDITED == 0)]
    kinds_seen = [sum(1 for a, b, *_ in edits if r_.fullmatch(text[text.rindex("Q: ", 0, a) + 3:a - 4])) for r_, _ in _ONE]
    changes = pic_rows[pic_rows[:, 3] == TURNS.index("change")]
    held_w = [words(p) + "." for p in HELD]
    to_held = [(bool(row[9] & TO_HELD), any(text[row[0]:row[1] - 1].endswith(w) for w in held_w)) for row in changes]
    flag_ok = all(f == h for f, h in to_held) and sum(f for f, _ in to_held) > 20 \
        and sum(bool(row[9] & TO_HELD) for row in edits) > 10 and not int((sp_p[:, 9] & TO_HELD).sum()) \
        and not int((sp[sp[:, 3] != TURNS.index("change")][:, 9] & TO_HELD).sum())
    say("7. changes of one word and questions about one word are there in numbers, of all three kinds, drawings "
        "from memory follow both kinds of change, and a change that makes a held-back picture is flagged", len(edits) > 150 and len(whole_ch) > 80 and len(ones) > 150
        and min(kinds_seen) > 30 and len(after_edit) > 60 and len(after_whole) > 40 and flag_ok
        and all(text[a:b - 1].startswith("Okay, your picture is a ") for a, b, *_ in edits[:500]),
        f"{len(edits):,} changes of one word (size, shape, way: {kinds_seen}), {len(whole_ch):,} of the whole picture, "
        f"{len(ones):,} questions about one word; drawn from memory after a change of one word {len(after_edit):,}, "
        f"after a change of the whole picture {len(after_whole):,}; {sum(f for f, _ in to_held)} changes make a "
        f"held-back picture ({sum(bool(row[9] & TO_HELD) for row in edits)} of them changes of one word), each flagged, "
        "none in practice")
    def shares(m):
        """Each thread's share of the questions and the characters a turn, over three readers of a million characters."""
        got = [m.reader(seed, 1_000_000, spans=True) for seed in (21, 22, 23)]
        asks = [sp_[sp_[:, 3] == 2] for _, sp_ in got]
        return ({SKILLS[k]: round(float(np.mean([100 * np.mean(a_[:, 2] == k) for a_ in asks])), 1) for k in range(len(KINDS))},
                sum(len(i_) for i_, _ in got) / sum(len(sp_) for _, sp_ in got))

    (share, per), (d_share, d_per) = shares(sys.modules[__name__]), shares(dw1)
    say("8. the rest of the text is desk_world's: over three readers of a million characters every thread is asked "
        "about in the same share to within 2 points, and a turn is about as long", min(share.values()) > 4
        and all(abs(share[k] - d_share[k]) < 2 for k in share) and abs(per - d_per) < 3,
        f"questions by thread {share} (desk_world {d_share}); characters a turn {per:.1f} (desk_world {d_per:.1f})")
    ids_l, sp_l = reader(12, 200_000, LONG_TURNS, spans=True)
    X, S_ = readers(3, 4, 5000, spans=True)
    say("9. long sessions and several readers work as in desk_world", len(sp_l) > 1000 and X.shape == (4, 5000)
        and not np.array_equal(X[0], X[1]) and all(s.shape[1] == 10 and int(s[:, 1].max()) <= 5000 for s in S_))
    is_draw = lambda rows: rows[rows[:, 3] == TURNS.index("draw")]  # noqa: E731
    paths, paths_p = (d_[d_[:, 9] & PATH > 0] for d_ in (is_draw(sp), is_draw(sp_p)))
    if not PATHS:
        say("10. no path is asked for (PATHS is off)", len(paths) == len(paths_p) == 0 and "path going" not in text + text_p)
    else:
        def asked(t, row):
            """The size and legs the request of this reply asks for."""
            m_ = _PATH.fullmatch(t[t.rindex("Q: ", 0, row[0]) + 3:row[0] - 4])
            return [n_ for n_, _ in SIZES].index(m_[1]), tuple(WAYS.index(d) for d in m_[2].split(", "))

        got, got_p = [(asked(text, row), row) for row in paths], [asked(text_p, row) for row in paths_p]
        quarter = all(len(hs) <= MAX_LEGS and all((b - a) % 4 in (1, 3) for a, b in zip(hs, hs[1:])) for hs in RUNS)
        sets_ok = (len(RUNS), len(NAMED_RUNS), len(UNNAMED), len(NEVER), len(HELD_SIZE), len(HELD_NAMED)) == (124, 32, 92, 15, 39, 16) \
            and len(set(RUNS)) == 124 and not (NEVER & NAMED_RUNS) and not (set(HELD_SIZE) & (NEVER | NAMED_RUNS)) \
            and all(not path_held(s_, hs)[0] for hs in HELD_SIZE for s_ in range(len(SIZES)) if s_ != HELD_SIZE[hs]) \
            and all(sum(path_held(s_, hs)[0] for s_ in range(len(SIZES))) == (4 if hs in NEVER else 1 if hs in HELD_SIZE else
                    sum((s_, hs) in HELD_NAMED for s_ in range(len(SIZES)))) for hs in RUNS)
        flags_ok = all(bool(row[8]) == path_held(*run)[0] and int(row[9] & (PATH_NEVER | PATH_OF_HELD)) == path_held(*run)[1]
                       for run, row in got) and not int((named_rows(sp)[:, 9] & (PATH | PATH_NEVER | PATH_OF_HELD)).sum())
        n_never, n_of_held = sum(bool(row[9] & PATH_NEVER) for _, row in got), sum(bool(row[9] & PATH_OF_HELD) for _, row in got)
        n_size = sum(bool(row[8]) for _, row in got) - n_never - n_of_held
        clean_p = not any(path_held(*run)[0] for run in got_p) and not ({hs for _, hs in got_p} & NEVER) \
            and not int(paths_p[:, 8].sum())
        held_steps = {"".join(STEPS[h] * SIZES[s_][1] for h in hs) for hs in RUNS for s_ in range(len(SIZES)) if path_held(s_, hs)[0]}
        say("10. paths: 124 runs of one to five legs, each leg a quarter turn from the one before, 32 of them the shapes'; "
            "about half the outright requests ask for one; held back from practice are the sixteen held-back pictures "
            "asked for as paths, 15 runs of legs at every size and one size of 39 others, each flagged in the test text; "
            "a practice reader is never asked for one and never draws its steps in any reply", quarter and sets_ok
            and flags_ok and clean_p and len(paths) > 150 and 0.35 < len(paths) / len(out_) < 0.65 and len(paths_p) > 150
            and min(n_never, n_of_held) > 5 and n_size > 2 and not (drew_p & held_steps),
            f"{len(paths):,} paths of {len(out_):,} outright requests in the test text: {n_never} of legs never practised, "
            f"{n_of_held} of held-back pictures, {n_size} of a practised run of legs at its held-back size; "
            f"{len(paths_p):,} in the practice text, none held back")
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "show"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sessions", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    text = decode(reader(a.seed, 12000))
    for sess in text.split("\n\n")[:a.sessions]:
        for q, ans in re.findall(r"Q: (.*)\nA: (.*)", sess):
            print(f"Q: {q}\nA: {ans}")
            if steps_of(ans):
                print("\n".join("        " + row for row in sketch(steps_of(ans))))
        print()


if __name__ == "__main__":
    main()
