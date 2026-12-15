"""A text for after v1.1: the eye, the companion's own drawings, and questions that need more than one fact
(16 December 2026). Written by Claude (an AI assistant made by Anthropic). Pass marks of its first runs:
pass_marks_v1_pilot6.txt.

WHY. v1 and v1.1 answer about one thing at a time: one fact, one cup, one room, one count, one picture. They
never look at a drawing, and they do not know what they themselves have drawn. This text adds five kinds of turn
that a companion at a desk needs, each worked out by rule like the rest, so a reply is still exactly right or not
(but for the picture it chooses itself, which is its own to choose):
  see    the person shows pen steps and asks what they are. The reply reads the legs off the steps and names them:
             Q: What is this: 666888?
             A: ru: a small left corner going right.
         A run of legs that is no shape's is called a path: "urul: a small path going up, right, up, left."
         (Without the legs said first, in a text that does not say them: "A small left corner going right.")
  drew   what the companion itself last drew, whoever asked for it and however long ago:
             Q: What did you draw?
             A: I drew a big left square going right.         (before any drawing: I have not drawn anything.)
  sum    everything the person has told about themself, in the order it was first told:
             Q: What do you know about me?
             A: Your dog's name is Rex, you live in Perth and your favourite colour is red.
         (nothing told: I don't know anything about you.)
  who    a room is asked about, not a person, so the place thread has to be read backwards:
             Q: Who is in the kitchen?
             A: Ben and Mia are in the kitchen.                (nobody known to be there: I don't know.)
  more   a count is compared, after whatever was got and lost: with another count, or with a number said:
             Q: Do I have more than three apples?
             A: You have five apples, so yes.                  (a count not told: I don't know.)
             Q: Do I have more apples than books?
             A: You have five apples and two books, so yes.
         The count is said before the yes or no, as the picture is said before it is drawn: pilot 4 found that what
         is worked out from memory comes out right far more often once memory has been said.
         Two counts are rarely both told in one session, so the first form is rare; its turns are flagged (64).
  choose the companion is asked to draw something of its own choosing, with nothing or one word given. It says
         what it has chosen and draws that:
             Q: Draw something.                             (or: Draw something big.  Draw a zigzag.  Draw
             A: Here is a big zigzag going up: ruru: 666666888888666666888888      something going up.)
         In this text the picture is drawn at random from those that fit. No reply is the one right reply, so
         such a turn is scored from the colon on: given the picture it was made to say, are the legs and steps
         its own? Whether it says a picture at all, and how many different ones, is a look at what it types by
         itself, not a figure of the test text. What it chose is what it then "drew" for the question above.
Everything else is the text this one is built on (BASE below: desk_world4.py's, with the picture and a drawing's
legs said first, and paths): the same characters, the same sixteen held-back pictures and held-back paths. A
practice reader is never shown a held-back picture's or path's steps to name; a test reader is.
About one turn in seven is of a new kind (P_NEW). A new turn is one more turn of its session: the session's turns
of the old kinds stay as many as they were going to be, so they are the base text's own, with new turns set between
them.

A reply's row keeps its ten columns. The kind of turn (column 4) has five new values, after desk_world's five:
see, drew, sum, who, more. The scripts written for the older texts count only the kinds they know, so their
figures stay figures of the same things. Two more flags in the last column, on new turns only: 64 a 'more' that
compares two counts, 128 steps shown that are a path's with no shape's name. No new turn carries an older flag.

usage (from lane_bench/):
  python -I -B -u desk_world6.py check
  python -I -B -u desk_world6.py show [--seed 1] [--sessions 2]
"""
import argparse
import importlib.util
import itertools
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE, BASE_MODULE = dict(SAY_FIRST=True, SAY_LEGS=True, PATHS=True), "desk_world4"   # the text this one is built on
_spec = importlib.util.spec_from_file_location(                 # a name of its own for each loading of this file
    ("desk_world6" if __name__ == "__main__" else __name__) + "_text", HERE / "desk_world2.py")
_text = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _text
_spec.loader.exec_module(_text)
for _k, _v in BASE.items():
    setattr(_text, _k, _v)
globals().update({k: v for k, v in vars(_text).items() if not k.startswith("__")})
tw = _text.tw

NEW = ("see", "drew", "sum", "who", "more", "choose")        # the new kinds of turn
ACTIVE = NEW                                                 # the new kinds this text asks (desk_world7.py:
#                                                              the picture's three alone; desk_world8.py: the talk's)
TURNS = _text.TURNS + NEW
P_NEW = 0.15                                                 # a turn is of a new kind
WEIGHT = dict(see=1, choose=1, drew=2, sum=2, who=2, more=2)  # among the kinds with something to say; the two that always have, less
P_EMPTY = 0.25                                               # a new kind is asked this often when its reply can only be the empty one
P_SEE_PATH, P_WHO_THERE = 0.5, 0.85                          # see: the steps shown are a path's; who: somebody is in the room asked about
P_TWO, P_MORE_UNTOLD = 0.9, 0.15                             # more: two told counts are compared; a count not told is asked about
TWO, SEE_PATH = 64, 128                                      # two more of the last column's flags: 'more' compares two counts;
#                                                              the steps shown are a path's with no shape's name
SEE = ("What is this: {s}?", "Look at this: {s}. What is it?")
DREW = ("What did you draw?", "What was your last drawing?")
SUM = ("What do you know about me?", "Tell me what you know about me.")
WHO = ("Who is in the {v}?", "Who is there in the {v}?")
MORE = ("Do I have more {x} than {y}?", "Have I got more {x} than {y}?")
MORE_N = ("Do I have more than {v}?", "Have I got more than {v}?")
NOT_DRAWN, KNOW_NOTHING = "I have not drawn anything.", "I don't know anything about you."
CHOOSE = ("Draw something.", "Draw anything you like.")
CHOOSE_ONE = ("Draw something {v}.", "Draw a {v}.", "Draw something going {v}.")   # by the word given: size, shape, way
P_CHOOSE_ONE = 0.6                                           # a choice has one word given


def name_of(s, heads):
    """What legs of size s along these headings are called: their shape's words if they are a shape's, else a path."""
    heads = tuple(heads)
    for k in range(len(SHAPES)):
        for w in range(len(WAYS)):
            if _text.heads_of((s, k, w)) == heads:
                return _text.words((s, k, w))
    return _text.path_words(s, heads)


def seen(s, heads):
    """The reply to steps shown: with SAY_LEGS the legs' letters, a colon and what they are called; else its name."""
    name = name_of(s, heads)
    if _text.SAY_LEGS:
        return "".join(LETTERS[h] for h in heads) + ": " + name + "."
    return name[0].upper() + name[1:] + "."


def listed(parts):
    """'a', 'a and b', 'a, b and c'."""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


class Session(_text.Session):
    """The base text's session, with the five new kinds of turn and a note of what the companion last drew:
    [its words as they were asked for, whether it is held back from practice, the turn]."""

    def __init__(self, r, turns, practice=False):
        super().__init__(r, turns, practice)
        self.drawn = None

    def add(self, q, a, skill, turn_kind, known=True, changes=0, gap=0):
        if turn_kind == "draw":                              # a drawing is being made: note what of
            what = _text.words(self.pic[0]) if q == "Draw my picture." else q[q.index("raw ") + 4:-1]
            self.drawn = [what, self._m[0], len(self.out)]
        super().add(q, a, skill, turn_kind, known, changes, gap)

    def extra(self):
        """With chance P_NEW the next turn is of a new kind. It is one more turn: the session's old kinds of turn
        stay as many as they were going to be, so they are the base text's own, with new turns set between them.
        A kind that could only give its empty reply here is chosen less often (P_EMPTY of an even share)."""
        r = self.r
        if not P_NEW or r.random() >= P_NEW:
            return False
        ready = dict(see=True, drew=bool(self.drawn), sum=bool(self.fact), who=bool(self.place), more=bool(self.count),
                     choose=True)
        empty = [k for k in NEW if not ready[k]]
        kind = self.pick(empty) if empty and r.random() < P_EMPTY * len(empty) / len(NEW) else \
            self.pick([k for k in NEW if ready[k] for _ in range(WEIGHT[k])])
        if kind not in ACTIVE:                               # a split text: this kind's turn is left out, so every
            return False                                     # kind asked comes about as often as with all six
        getattr(self, "_" + kind)()
        self.n_turns += 1
        return True

    def _see(self):
        if _text.PATHS and self.r.random() < P_SEE_PATH:
            s, hs = self.pick_path()                         # a practice reader: never a held-back one
        else:
            p = self.pick(self.pool)
            s, hs = p[0], _text.heads_of(p)
        held = _text.path_held(s, hs)[0]
        steps = "".join(STEPS[h] * SIZES[s][1] for h in hs)
        self._m = (int(held), SEE_PATH if hs not in NAMED_RUNS else 0)   # not the PATH flag: that one is a drawing's
        self.add(self.pick(SEE).format(s=steps), seen(s, hs), "draw", "see")

    def _choose(self):
        """A picture of the companion's own choosing: any of this reader's pictures, or any with the one word given."""
        r, cand, q = self.r, list(self.pool), None
        if r.random() < P_CHOOSE_ONE:
            i = int(r.random() * 3)
            v = int(r.random() * (len(SIZES), len(SHAPES), len(WAYS))[i])
            cand = [p for p in cand if p[i] == v]
            q = CHOOSE_ONE[i].format(v=_text.word(cand[0], i))
        p = self.pick(cand)
        self._m = (int(p in HELD), 0)
        self.drawn = [_text.words(p), int(p in HELD), len(self.out)]
        self.add(q or self.pick(CHOOSE), f"Here is {_text.words(p)}: {_text.draws(p)}", "draw", "choose")

    def _drew(self):
        t = len(self.out)
        if not self.drawn:
            return self.add(self.pick(DREW), NOT_DRAWN, "draw", "drew", False, 0, 0)
        self._m = (int(self.drawn[1]), 0)
        self.add(self.pick(DREW), f"I drew {self.drawn[0]}.", "draw", "drew", True, 0, t - self.drawn[2])

    def _sum(self):
        t, got = len(self.out), list(self.fact.items())      # in the order each was first told
        if not got:
            return self.add(self.pick(SUM), KNOW_NOTHING, "fact", "sum", False, 0, 0)
        said = listed(["y" + tw.SLOTS[item]["ans"].format(v=rec[0])[:-1] for item, rec in got])
        self.add(self.pick(SUM), said[0].upper() + said[1:] + ".", "fact", "sum", True, sum(rec[1] for _, rec in got),
                 t - max(rec[2] for _, rec in got))

    def _who(self):
        t, rooms = len(self.out), {}
        for name, rec in self.place.items():                 # in the order each was first placed
            rooms.setdefault(rec[0], []).append((name, rec))
        room = self.pick(list(rooms)) if rooms and self.r.random() < P_WHO_THERE else \
            self.pick([x for x in tw.ROOMS if x not in rooms])
        q, there = self.pick(WHO).format(v=room), rooms.get(room, [])
        if not there:
            return self.add(q, IDK, "place", "who", False, 0, 0)
        names = [n for n, _ in there]
        a = f"{names[0]} is in the {room}." if len(names) == 1 else f"{listed(names)} are in the {room}."
        self.add(q, a, "place", "who", True, sum(rec[1] for _, rec in there), t - max(rec[2] for _, rec in there))

    def _more(self):
        """Two counts compared when two are told (P_TWO of the time), else one count against a number said."""
        r, t, told = self.r, len(self.out), list(self.count.items())
        if len(told) >= 2 and r.random() < P_TWO:
            (x, rx), (y, ry) = told[0], told[1]
            if r.random() < 0.5:
                (x, rx), (y, ry) = (y, ry), (x, rx)
            a = f"You have {tw.things(rx[0], x)} and {tw.things(ry[0], y)}, so {'yes' if rx[0] > ry[0] else 'no'}."
            self._m = (0, TWO)
            return self.add(self.pick(MORE).format(x=tw.THINGS[x][1], y=tw.THINGS[y][1]), a, "count", "more", True,
                            rx[1] + ry[1], t - min(rx[2], ry[2]))
        untold = [k for k in range(len(tw.THINGS)) if k not in self.count]
        if told and r.random() >= P_MORE_UNTOLD:             # a count that was told, against a number near it
            x, rx = self.pick(told)
            c = rx[0]                                        # yes and no about as often: the number said is 1 to 9
            n = self.pick(list(range(max(1, c - 2), c))) if c >= 2 and (c > 9 or r.random() < 0.5) else \
                self.pick(list(range(max(1, c), min(9, c + 2) + 1)))
            a = f"You have {tw.things(rx[0], x)}, so {'yes' if rx[0] > n else 'no'}."
            return self.add(self.pick(MORE_N).format(v=tw.things(n, x)), a, "count", "more", True, rx[1], t - rx[2])
        x = self.pick(untold)                                # a count that was not told
        if r.random() < 0.5:
            q = self.pick(MORE_N).format(v=tw.things(1 + int(r.random() * 9), x))
        else:
            y = self.pick([k for k in range(len(tw.THINGS)) if k != x])
            if r.random() < 0.5:
                x, y = y, x
            q = self.pick(MORE).format(x=tw.THINGS[x][1], y=tw.THINGS[y][1])
        self.add(q, IDK, "count", "more", False, 0, 0)


# ------------------------------------------------------------------------------------ an independent reading
_NAME = "dog|cat|sister|brother|friend|teacher"
_NO = r"(?:No, |Actually, )?"
_MY = r"(?:My|No, my|Actually, my)"
_FACTS = ((re.compile(rf"{_MY} ({_NAME})'s name is (\w+)\."), "your {0}'s name is {1}"),
          (re.compile(rf"{_MY} ({_NAME}) is called (\w+)\."), "your {0}'s name is {1}"),
          (re.compile(rf"{_MY} favourite (colour|food) is (\w+)\."), "your favourite {0} is {1}"),
          (re.compile(rf"{_NO}I (like) (\w+) best\."), "your favourite colour is {1}"),
          (re.compile(rf"{_NO}I (love) (\w+)\."), "your favourite food is {1}"),
          (re.compile(rf"{_NO}I (live) in (\w+)\."), "you live in {1}"),
          (re.compile(rf"{_MY} (home) is in (\w+)\."), "you live in {1}"))
_KEY = {"like": "colour", "love": "food", "live": "town", "home": "town"}
_HAVE_A = re.compile(rf"I have a ({_NAME})\.")
_PLACED = re.compile(r"(\w+) (?:is in|goes to|walks to) the (\w+)\.")
_NUMBER = "no one two three four five six seven eight nine ten".split()
_COUNT = re.compile(r"I have (\w+) (\w+?)s?\.")
_GET = re.compile(r"I get (\w+) more (\w+?)s?\.")
_LOSE = re.compile(r"I (?:lose|give away) (\w+) (\w+?)s?\.")
_SEE = re.compile(r"(?:What is this: ([6842]+)\?|Look at this: ([6842]+)\. What is it\?)")
_DREW = ("What did you draw?", "What was your last drawing?")
_SUM = ("What do you know about me?", "Tell me what you know about me.")
_WHO = re.compile(r"Who is (?:there )?in the (\w+)\?")
_MORE = re.compile(r"(?:Do I have|Have I got) more (\w+?)s than (\w+?)s\?")
_MORE_N = re.compile(r"(?:Do I have|Have I got) more than (\w+) (\w+?)s?\?")
_STEP_WAY = {"6": ("r", "right"), "8": ("u", "up"), "4": ("l", "left"), "2": ("d", "down")}
_SIZE_OF = {2: "tiny", 3: "small", 4: "medium", 6: "big"}
_SHAPE_OF = {"0": "line", "01": "left corner", "03": "right corner", "012": "left hook", "032": "right hook",
             "0123": "left square", "0321": "right square", "0101": "zigzag"}
_CHOSE = ((re.compile(rf"Draw something ({_text._SIZE})\."), 0), (re.compile(rf"Draw a ({_text._SHAPE})\."), 1),
          (re.compile(rf"Draw something going ({_text._WAY})\."), 2))
_HERE = re.compile(rf"Here is (a ({_text._SIZE}) ({_text._SHAPE}) going ({_text._WAY})): .*")
_base_reread, _base_reader = _text.reread, _text.reader


def reader(seed, n_chars, turns=PRACTICE_TURNS, spans=False):
    """The base text's reader. A 'choose' reply is recorded from after the colon that follows the picture it says:
    what comes before is the companion's own choice and no reply is the one right one."""
    got = _base_reader(seed, n_chars, turns, spans)
    if spans:
        text = None
        for j in np.flatnonzero(got[1][:, 3] == TURNS.index("choose")):
            text = text or decode(got[0])
            got[1][j, 0] = text.index(": ", got[1][j, 0]) + 2
    return got


def _many(n, thing):
    return f"{_NUMBER[n]} {thing}{'' if n == 1 else 's'}"


def _named(steps):
    """What steps shown are called, worked out from the steps alone, apart from name_of() and seen()."""
    legs = [(d, len(list(g))) for d, g in itertools.groupby(steps)]
    size, ways = _SIZE_OF[legs[0][1]], [_STEP_WAY[d][1] for d, _ in legs]
    turn = "6842".index(legs[0][0])
    shape = _SHAPE_OF.get("".join(str(("6842".index(d) - turn) % 4) for d, _ in legs))
    name = f"a {size} {shape} going {ways[0]}" if shape else f"a {size} path going {', '.join(ways)}"
    if _text.SAY_LEGS:
        return "".join(_STEP_WAY[d][0] for d, _ in legs) + ": " + name + "."
    return name[0].upper() + name[1:] + "."


def reread(text):
    """Work every reply out again from the questions alone, with patterns written apart from the generator: the new
    kinds of turn here, the rest by the base text's own independent reading of the session with the new turns
    taken out. Returns the list of (reply in the text, reply worked out) for every turn of every session."""
    out = []
    for sess in text.split("\n\n"):
        turns = re.findall(r"Q: (.*)\nA: (.*)", sess)
        fact, place, count, pic, drew, pending, wants, rest = {}, {}, {}, None, None, None, [], []
        for q, a in turns:
            want = None
            see, who, more, more_n = _SEE.fullmatch(q), _WHO.fullmatch(q), _MORE.fullmatch(q), _MORE_N.fullmatch(q)
            given = next(((r_.fullmatch(q)[1], i) for r_, i in _CHOSE if r_.fullmatch(q)), None)
            if given or q in ("Draw something.", "Draw anything you like."):
                here = _HERE.fullmatch(a)                    # its own choice: any picture that fits, then that picture drawn
                fits = here and (not given or here[2 + given[1]] == given[0])
                want = f"Here is {here[1]}: {_text._draws([here[2], here[3], here[4]])}" if fits else "(a picture that fits, drawn)"
                drew = here[1] if fits else drew
            elif see:
                want = _named(see[1] or see[2])
            elif q in _DREW:
                want = f"I drew {drew}." if drew else "I have not drawn anything."
            elif q in _SUM:
                said = list(fact.values())
                want = (said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]) if said else None
                want = want[0].upper() + want[1:] + "." if want else "I don't know anything about you."
            elif who:
                there = [n for n, room in place.items() if room == who[1]]
                want = "I don't know." if not there else f"{there[0]} is in the {who[1]}." if len(there) == 1 else \
                    f"{' and '.join(there)} are in the {who[1]}."
            elif more:
                if more[1] in count and more[2] in count:
                    x, y = count[more[1]], count[more[2]]
                    want = f"You have {_many(x, more[1])} and {_many(y, more[2])}, so {'yes' if x > y else 'no'}."
                else:
                    want = "I don't know."
            elif more_n:
                x = count.get(more_n[2])
                want = "I don't know." if x is None else \
                    f"You have {_many(x, more_n[2])}, so {'yes' if x > _NUMBER.index(more_n[1]) else 'no'}."
            else:                                            # an old kind of turn: keep what it tells
                rest.append((q, a))
                told = next(((m_, said) for r_, said in _FACTS for m_ in [r_.fullmatch(q)] if m_), None)
                have_a, placed = _HAVE_A.fullmatch(q), _PLACED.fullmatch(q)
                got, lost, has = _GET.fullmatch(q), _LOSE.fullmatch(q), _COUNT.fullmatch(q)
                m, path = _text._PIC.search(q), _text._PATH.fullmatch(q)
                one = next(((r_.fullmatch(q), i) for r_, i in _text._ONE if r_.fullmatch(q)), None)
                if pending and re.fullmatch(r"\w+\.", q):
                    fact[pending] = f"your {pending}'s name is {q[:-1]}"
                elif told:
                    fact[_KEY.get(told[0][1], told[0][1])] = told[1].format(told[0][1], told[0][2])
                elif placed:
                    place[placed[1]] = placed[2]
                elif has and has[1] in _NUMBER:
                    count[has[2]] = _NUMBER.index(has[1])
                elif got:
                    count[got[2]] += _NUMBER.index(got[1])
                elif lost:
                    count[lost[2]] -= _NUMBER.index(lost[1])
                elif m and re.fullmatch(r"(?:My picture is|I want|No, my picture is|Actually, I want) .*\.", q):
                    pic = [m[1], m[2], m[3]]
                elif one:
                    pic[one[1]] = one[0][1]
                elif path:
                    drew = f"a {path[1]} path going {path[2]}"
                elif m and re.fullmatch(r"(?:Please draw|Draw) .*\.", q):
                    drew = m[0]
                elif q == "Draw my picture." and pic:
                    drew = f"a {pic[0]} {pic[1]} going {pic[2]}"
                pending = have_a[1] if have_a else None
            wants.append(want)
        other = iter(_base_reread("".join(f"Q: {q}\nA: {a}\n" for q, a in rest))) if rest else iter(())
        for (q, a), w in zip(turns, wants):
            out.append((a, next(other)[1] if w is None else w))
    return out


def draws_said(m):
    """What draws the picture a 'choose' reply says (a match of _HERE), worked out from its words."""
    return _text._draws([m[2], m[3], m[4]])


def novel(q):
    """Whether a line names or shows something held back from practice."""
    see = _SEE.fullmatch(q)
    if see:
        legs = [(STEPS.index(d), len(list(g))) for d, g in itertools.groupby(see[1] or see[2])]
        return _text.path_held([n for _, n in SIZES].index(legs[0][1]), tuple(h for h, _ in legs))[0]
    return _text.novel(q)


def check_split():
    """The selftest of a text that asks only some of the new kinds (ACTIVE): the picture's three, or the talk's."""
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    global P_NEW, ACTIVE
    base = importlib.import_module(BASE_MODULE)
    kind = lambda rows, k: rows[rows[:, 3] == TURNS.index(k)]  # noqa: E731
    old = lambda rows: rows[rows[:, 3] < len(TURNS) - len(NEW)]  # noqa: E731
    ids, sp = reader(11, 600_000, spans=True)
    text = decode(ids)
    say("1. every character is in desk_world's character set (65 symbols, none added), and the text is the same "
        "when made twice", int(ids.max()) < V - 1 and np.array_equal(ids, reader(11, 600_000)) and V == 65,
        f"{len(ids):,} characters")
    ids_p, sp_p = reader(PRACTICE_FROM + 5, 600_000, spans=True)
    text_p = decode(ids_p)
    pairs, pairs_p = reread(text[:text.rindex("\n\n")]), reread(text_p[:text_p.rindex("\n\n")])
    bad = [(a, w) for a, w in pairs + pairs_p if a != w]
    say("2. an independent reading of the questions alone gives every reply of a test reader's text and of a practice "
        "reader's", pairs and pairs_p and not bad,
        f"{len(pairs) + len(pairs_p):,} turns" + (f"; first mismatch {bad[0]}" if bad else ""))
    n_new, n_new_p = {k: len(kind(sp, k)) for k in NEW}, {k: len(kind(sp_p, k)) for k in NEW}
    say(f"3. only the kinds this text asks ({', '.join(ACTIVE)}) are there, each in numbers, for a test reader and a "
        "practice reader", all((n[k] > 100) if k in ACTIVE else n[k] == 0 for n in (n_new, n_new_p) for k in NEW),
        f"{n_new}")
    sp_long = reader(21, 3_000_000, spans=True)[1]            # a longer text: a kind has about a thousand turns in it
    keep, ACTIVE = ACTIVE, NEW
    try:
        sp_all = reader(21, 3_000_000, spans=True)[1]
    finally:
        ACTIVE = keep
    rate = lambda rows, k: len(kind(rows, k)) / len(old(rows))  # noqa: E731
    ratio = {k: round(rate(sp_long, k) / rate(sp_all, k), 2) for k in ACTIVE}
    say("4. each kind asked comes as often, by the turns of the old kinds, as in the text with all six (to within a "
        "sixth; three million characters of each)", all(0.85 < v < 1.17 for v in ratio.values()),
        f"{ratio}; {100 * sum(n_new.values()) / len(sp):.1f}% of this text's turns are of a new kind")
    keep_p, P_NEW = P_NEW, 0.0
    try:
        same = all(np.array_equal(a, b) for seed in (11, 12, PRACTICE_FROM + 5) for turns in (PRACTICE_TURNS, LONG_TURNS)
                   for a, b in zip(reader(seed, 200_000, turns, spans=True), base.reader(seed, 200_000, turns, spans=True)))
    finally:
        P_NEW = keep_p
    say(f"5. with no turn of a new kind this text is {BASE_MODULE}.py's to the character, reply tables too (three "
        "readers, two session lengths)", same)

    def shares(rows_list):
        asks = [r_[r_[:, 3] == 2] for r_ in rows_list]
        return {SKILLS[k]: round(float(np.mean([100 * np.mean(a_[:, 2] == k) for a_ in asks])), 1) for k in range(len(KINDS))}

    mine = shares([old(reader(seed, 1_000_000, spans=True)[1]) for seed in (21, 22, 23)])
    theirs = shares([base.reader(seed, 1_000_000, spans=True)[1] for seed in (21, 22, 23)])
    say(f"6. among the old kinds of turn every thread is asked about in the same share as in {BASE_MODULE}.py, to "
        "within 2 points (three readers of a million characters)", all(abs(mine[k] - theirs[k]) < 2 for k in mine),
        f"{mine} ({BASE_MODULE}: {theirs})")
    not_ch = sp[sp[:, 3] != TURNS.index("choose")]
    new_rows = sp[sp[:, 3] >= len(TURNS) - len(NEW)]
    clean = not int((new_rows[:, 9] & (EDITED | ONE_WORD | TO_HELD | PATH | PATH_NEVER | PATH_OF_HELD)).sum())
    held_p = int(sp_p[sp_p[:, 3] >= len(TURNS) - len(NEW)][:, 8].sum())
    say("7. each recorded reply starts after 'A: ' and ends with its newline; no new turn carries an older flag; a "
        "practice reader's new turns show, say and choose nothing held back",
        all(text[a - 3:a] == "A: " and text[a:b].endswith("\n") and "\n" not in text[a:b - 1] for a, b, *_ in not_ch[:6000])
        and clean and held_p == 0)
    if "choose" in ACTIVE:
        ch_t = kind(sp, "choose")
        got = []
        for row in ch_t:
            a0 = text.rindex("A: ", 0, row[0]) + 3
            got.append((_HERE.fullmatch(text[a0:row[1] - 1]), text[row[0]:row[1] - 1]))
        say("8. a picture of its own choosing is recorded from after the colon and is the picture it says, drawn; many "
            "different pictures are chosen", all(m_ and rec == draws_said(m_) for m_, rec in got)
            and len({m_[1] for m_, _ in got}) > 80, f"{len(ch_t):,} choices, {len({m_[1] for m_, _ in got})} different pictures")
    ids_l, sp_l = reader(12, 200_000, LONG_TURNS, spans=True)
    X, S_ = readers(3, 4, 5000, spans=True)
    say("9. long sessions and several readers work as in desk_world", len(sp_l) > 1000 and X.shape == (4, 5000)
        and not np.array_equal(X[0], X[1]) and all(s.shape[1] == 10 and int(s[:, 1].max()) <= 5000 for s in S_)
        and min(len(kind(sp_l, k)) for k in ACTIVE) > 20)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return ok


def check():
    if ACTIVE != NEW:
        return check_split()
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    global P_NEW
    base = importlib.import_module(BASE_MODULE)
    ids, sp = reader(11, 600_000, spans=True)
    text = decode(ids)
    say("1. every character is in desk_world's character set (65 symbols, none added), and the text is the same "
        "when made twice", int(ids.max()) < V - 1 and np.array_equal(ids, reader(11, 600_000)) and V == 65,
        f"{len(ids):,} characters")
    ids_p, sp_p = reader(PRACTICE_FROM + 5, 600_000, spans=True)
    text_p = decode(ids_p)
    pairs, pairs_p = reread(text[:text.rindex("\n\n")]), reread(text_p[:text_p.rindex("\n\n")])
    bad = [(a, w) for a, w in pairs + pairs_p if a != w]
    say("2. an independent reading of the questions alone gives every reply of a test reader's text and of a practice "
        "reader's, the new kinds of turn included", pairs and pairs_p and not bad,
        f"{len(pairs) + len(pairs_p):,} turns" + (f"; first mismatch {bad[0]}" if bad else ""))
    keep, P_NEW = P_NEW, 0.0
    try:
        same = all(np.array_equal(a, b) for seed in (11, 12, PRACTICE_FROM + 5) for turns in (PRACTICE_TURNS, LONG_TURNS)
                   for a, b in zip(reader(seed, 200_000, turns, spans=True), base.reader(seed, 200_000, turns, spans=True)))
    finally:
        P_NEW = keep
    say(f"3. with no turn of a new kind this text is {BASE_MODULE}.py's to the character, reply tables too (three "
        "readers, two session lengths)", same)
    kind = lambda rows, k: rows[rows[:, 3] == TURNS.index(k)]  # noqa: E731
    n_new = {k: len(kind(sp, k)) for k in NEW}
    known = {k: round(100 * float(kind(sp, k)[:, 4].mean()), 1) for k in NEW if k not in ("see", "choose")}
    share = 100 * sum(n_new.values()) / len(sp)
    say("4. each new kind of turn is there in numbers, about one turn in seven is of a new kind, and each kind with "
        "an empty reply has it in a part of its turns and not in most", min(n_new.values()) > 150 and 13 < share < 17
        and all(50 < v < 97 for v in known.values()), f"{n_new}; {share:.1f}% of turns; with something to say {known}")
    see_t, see_p = kind(sp, "see"), kind(sp_p, "see")
    shown = lambda t, rows: [t[t.rindex("Q: ", 0, a) + 3:a - 4] for a, *_ in rows]  # noqa: E731
    held_shown = [q for q in shown(text, see_t) if novel(q)]
    paths = int((see_t[:, 9] & SEE_PATH > 0).sum())
    new_rows = sp[sp[:, 3] >= len(TURNS) - len(NEW)]
    clean = not int((new_rows[:, 9] & (EDITED | ONE_WORD | TO_HELD | PATH | PATH_NEVER | PATH_OF_HELD)).sum())
    say("5. steps shown are named: shapes and paths both, a held-back picture's or path's steps only to test readers, "
        "each such turn flagged; no reply of a new kind holds a pen step", len(held_shown) == int(see_t[:, 8].sum()) > 20
        and not any(novel(q) for q in shown(text_p, see_p)) and not int(see_p[:, 8].sum())
        and (0.14 < paths / len(see_t) < 0.30 if _text.PATHS else paths == 0)
        and not any(set(text[a:b - 1]) & set(STEPS) for k in NEW if k != "choose" for a, b, *_ in kind(sp, k)) and clean,
        f"{len(see_t):,} shown to the test reader, {paths} of them paths with no shape's name, {len(held_shown)} held back; "
        f"{len(see_p):,} to the practice reader, none held back")
    old = lambda rows: rows[rows[:, 3] < len(TURNS) - len(NEW)]  # noqa: E731
    drew_t = kind(sp, "drew")
    drew_p_held = int(kind(sp_p, "drew")[:, 8].sum())
    two = len(re.findall(r"A: \w+ and \w+ are in the \w+\.", decode(reader(21, 3_000_000))))   # rare: a longer text
    both = sum(1 for a, b, *_ in kind(sp, "more") if " and " in text[a:b - 1])
    flagged = int((kind(sp, "more")[:, 9] & TWO > 0).sum()) == both and not int((old(sp)[:, 9] & TWO).sum())
    one_n = sum(1 for a, b, _, _, kn, *_ in kind(sp, "more") if kn and " and " not in text[a:b - 1])
    lens = [text[a:b - 1].count(",") + text[a:b - 1].count(" and ") + 1 for a, b, _, _, kn, *_ in kind(sp, "sum") if kn]
    yes = sum(1 for a, b, *_ in kind(sp, "more") if text[a:b - 1].endswith(", so yes."))
    no = sum(1 for a, b, *_ in kind(sp, "more") if text[a:b - 1].endswith(", so no."))
    say("6. the replies have their variety: what was drawn is a held-back thing only for test readers; rooms with one "
        "and with two people; one, two and three things known about the person; a count against a number and "
        "against another count; yes and no both", drew_p_held == 0 and int(drew_t[:, 8].sum()) > 5 and two > 0
        and {1, 2, 3} <= set(lens) and min(yes, no) > 30 and both > 10 and flagged and one_n > 60,
        f"{int(drew_t[:, 8].sum())} test replies say a held-back thing was drawn; {two} rooms with two people in three "
        f"million characters; things "
        f"known {sorted(set(lens))}; {one_n} counts against a number, {both} against another count; yes {yes}, no {no}")

    def shares(rows_list):
        asks = [r_[r_[:, 3] == 2] for r_ in rows_list]
        return {SKILLS[k]: round(float(np.mean([100 * np.mean(a_[:, 2] == k) for a_ in asks])), 1) for k in range(len(KINDS))}

    mine = shares([old(reader(seed, 1_000_000, spans=True)[1]) for seed in (21, 22, 23)])
    theirs = shares([base.reader(seed, 1_000_000, spans=True)[1] for seed in (21, 22, 23)])
    say(f"7. among the old kinds of turn every thread is asked about in the same share as in {BASE_MODULE}.py, to "
        "within 2 points (three readers of a million characters)", all(abs(mine[k] - theirs[k]) < 2 for k in mine),
        f"{mine} ({BASE_MODULE}: {theirs})")
    not_ch = sp[sp[:, 3] != TURNS.index("choose")]
    say("8. each recorded reply starts after 'A: ' and ends with its newline",
        all(text[a - 3:a] == "A: " and text[a:b].endswith("\n") and "\n" not in text[a:b - 1] for a, b, *_ in not_ch[:6000]))
    ch_t, ch_p = kind(sp, "choose"), kind(sp_p, "choose")

    def chosen(t, row):
        """(the request, the picture said, what is recorded) of a 'choose' turn."""
        a0 = t.rindex("A: ", 0, row[0]) + 3
        return t[t.rindex("Q: ", 0, a0) + 3:a0 - 4], _HERE.fullmatch(t[a0:row[1] - 1]), t[row[0]:row[1] - 1]

    got_t, got_p = [chosen(text, row) for row in ch_t], [chosen(text_p, row) for row in ch_p]
    said_p = {m_[1] for _, m_, _ in got_p}
    held_said = {words(p) for p in HELD}
    pics = {m_[1] for _, m_, _ in got_t}
    one = [sum(1 for q, _, _ in got_t if r_.fullmatch(q)) for r_, _ in _CHOSE]
    say("9. a picture of its own choosing: the reply says a picture that fits the request and then draws that picture; "
        "it is recorded from after the colon; with nothing given and with a size, a shape or a way given; many "
        "different pictures are chosen; a practice reader never chooses a held-back one and a test reader does, flagged",
        all(m_ and rec == draws_said(m_) and text[row[0] - 2:row[0]] == ": " for (q, m_, rec), row in zip(got_t, ch_t))
        and min(one) > 20 and sum(one) < len(ch_t) and len(pics) > 80 and not (said_p & held_said)
        and not int(ch_p[:, 8].sum()) and int(ch_t[:, 8].sum()) == sum(m_[1] in held_said for _, m_, _ in got_t) > 5,
        f"{len(ch_t):,} choices in the test text ({one} with a size, a shape, a way given), {len(pics)} different pictures, "
        f"{int(ch_t[:, 8].sum())} of them held-back ones; {len(ch_p):,} in the practice text, none held back")
    ids_l, sp_l = reader(12, 200_000, LONG_TURNS, spans=True)
    X, S_ = readers(3, 4, 5000, spans=True)
    say("10. long sessions and several readers work as in desk_world", len(sp_l) > 1000 and X.shape == (4, 5000)
        and not np.array_equal(X[0], X[1]) and all(s.shape[1] == 10 and int(s[:, 1].max()) <= 5000 for s in S_)
        and min(len(kind(sp_l, k)) for k in NEW) > 20)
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
    text = decode(reader(a.seed, 16000))
    for sess in text.split("\n\n")[:a.sessions]:
        for q, ans in re.findall(r"Q: (.*)\nA: (.*)", sess):
            print(f"Q: {q}\nA: {ans}")
            see = _SEE.fullmatch(q)
            steps = (see[1] or see[2]) if see else steps_of(ans)
            if steps:
                print("\n".join("        " + row for row in sketch(steps)))
        print()


for _name in ("Session", "TURNS", "reread", "reader", "novel", "check", "main"):   # the base text's own functions find these by name
    setattr(_text, _name, globals()[_name])

if __name__ == "__main__":
    main()
