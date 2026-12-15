"""v1's text: talk_world.py's typed conversations with a picture in them (15 December 2026).
Written by Claude (an AI assistant made by Anthropic). The page this serves: shared_board/claude/V1_SPEC.md.

Everything talk_world.py's sessions hold (facts, cups, rooms, counts, a light, greetings) and one thing more: a
picture. The person says what their picture is, changes it, asks what it is, and asks for it to be drawn. A
drawing is a reply made of pen steps, one a beat, where any other reply is made of letters:

  Q: My picture is a big left hook going up.
  A: Okay, your picture is a big left hook going up.
  Q: Hello.
  A: Hello!
  Q: Draw my picture.
  A: 888888444444222222

The four step symbols are the number pad's arrows: 6 right, 8 up, 4 left, 2 down. One symbol moves the pen one
step with the pen down. So the hand's lines are driven the way the key lines are: one of them a beat. (A smooth
hand, pen-up moves and an eye are not in this text.)

A picture is one of eight shapes made of straight legs with quarter turns (circuit_plan.py's eight wishes), small
(3 steps a leg) or big (6), its first leg going right, up, left or down: 64 pictures. "Draw my picture." has to be
answered from what the session said last, like any other question about a thing told; "Draw a small zigzag going
left." asks for a picture outright. Eight of the 64 pictures are held back: practice readers never meet them, in
any kind of turn, and test readers do, so a test can ask for a picture whose three words were each practised but
never together.

The module offers what talk_world.py offers under the same names (reader, readers, encode, decode, reread, V,
SKILLS, KINDS, PRACTICE_TURNS, LONG_TURNS, IDK), so the scripts written for that text can be pointed at this one.

usage (from lane_bench/):
  python -I -B -u desk_world.py check
  python -I -B -u desk_world.py show [--seed 1] [--sessions 2]
"""
import argparse
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import world_speech as tw  # noqa: E402

STEPS = "6842"                                               # right, up, left, down: heading h is STEPS[h]
CHARS = tw.CHARS + STEPS
V = len(CHARS) + 1                                           # one spare slot, never used, as in talk_world
_TABLE = np.full(256, V - 1, dtype=np.uint8)
for _i, _c in enumerate(CHARS):
    _TABLE[ord(_c)] = _i

SHAPES = (("line", (0,)), ("left corner", (0, 1)), ("right corner", (0, 3)), ("left hook", (0, 1, 2)),
          ("right hook", (0, 3, 2)), ("left square", (0, 1, 2, 3)), ("right square", (0, 3, 2, 1)),
          ("zigzag", (0, 1, 0, 1)))                         # circuit_plan.WISHES: a leg's heading in quarter turns
SIZES = (("small", 3), ("big", 6))                           # steps a leg
WAYS = ("right", "up", "left", "down")                       # where the first leg goes
PICTURES = tuple((s, k, w) for s in range(len(SIZES)) for k in range(len(SHAPES)) for w in range(len(WAYS)))
HELD = frozenset(((1, 0, 1), (0, 1, 3), (1, 2, 2), (0, 3, 0), (1, 4, 3), (0, 5, 1), (1, 6, 0), (0, 7, 2)))
PRACTISED = tuple(p for p in PICTURES if p not in HELD)
PRACTICE_FROM = 10 ** 12                                     # readers numbered from here are practice readers
IDK = tw.IDK
KINDS = tw.KINDS + ("picture",)
SKILLS = KINDS + ("fill", "draw")                            # "draw": a picture asked for outright, nothing to remember
TURNS = ("tell", "change", "ask", "fill", "draw")            # "draw": the reply is pen steps
P_PICTURE, P_OUTRIGHT = 0.7, 0.05                            # a session has a picture; a turn asks for one outright
P_ASK_PIC, P_DRAW_IT = 0.3, 0.5                              # a question goes to the picture; it asks for it drawn
PRACTICE_TURNS, LONG_TURNS = tw.PRACTICE_TURNS, tw.LONG_TURNS


def words(p):
    s, k, w = p
    return f"a {SIZES[s][0]} {SHAPES[k][0]} going {WAYS[w]}"


def strokes(p):
    s, k, w = p
    return "".join(STEPS[(h + w) % 4] * SIZES[s][1] for h in SHAPES[k][1])


def points(steps):
    """The pen's places, in steps from where it started, y upwards; symbols that are not steps are passed over."""
    x = y = 0
    out = [(0, 0)]
    for c in steps:
        if c in STEPS:
            dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[STEPS.index(c)]
            x, y = x + dx, y + dy
            out.append((x, y))
    return out


def sketch(steps):
    """The drawing as lines of text: 'o' where the pen went down, '#' along its way, '*' where it stopped."""
    pts = points(steps)
    if len(pts) < 2:
        return ["(no pen steps)"]
    x0, y1 = min(p[0] for p in pts), max(p[1] for p in pts)
    wide, high = max(p[0] for p in pts) - x0 + 1, y1 - min(p[1] for p in pts) + 1
    grid = [[" "] * (2 * wide - 1) for _ in range(high)]
    for i, (x, y) in enumerate(pts):
        col, row = 2 * (x - x0), y1 - y
        grid[row][col] = "o" if i == 0 else "*" if i == len(pts) - 1 else "#"
        if i and pts[i - 1][1] == y:                         # a step sideways: fill the gap the wide spacing leaves
            grid[row][col + (1 if pts[i - 1][0] > x else -1)] = "#"
    return ["".join(r).rstrip() for r in grid]


class Session(tw.Session):
    """talk_world's session with, in seven of ten, a picture: [picture, changes, turn of last telling]."""

    def __init__(self, r, turns, practice=False):
        super().__init__(r, turns)
        self.pool = PRACTISED if practice else PICTURES
        if r.random() < P_PICTURE:
            self.kinds.append("picture")
        self.pic = None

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
        self.pic = [p, 0, t]

    def change(self, kind, item):
        if kind != "picture":
            return super().change(kind, item)
        t, p = len(self.out), self.pick(self.pool)
        while p == self.pic[0]:
            p = self.pick(self.pool)
        q = self.pick(("No, my picture is {p}.", "Actually, I want {p}.")).format(p=words(p))
        self.add(q, f"Okay, your picture is {words(p)}.", "picture", "change")
        self.pic = [p, self.pic[1] + 1, t]

    def ask(self, kind, item):
        if kind != "picture":
            return super().ask(kind, item)
        t, rec = len(self.out), self.pic
        draw = self.r.random() < P_DRAW_IT
        q = "Draw my picture." if draw else self.pick(("What is my picture?", "Which picture do I want?"))
        if not rec:
            self.add(q, IDK, "picture", "ask", False, 0, 0)
        elif draw:
            self.add(q, strokes(rec[0]), "picture", "draw", True, rec[1], t - rec[2])
        else:
            self.add(q, f"Your picture is {words(rec[0])}.", "picture", "ask", True, rec[1], t - rec[2])

    def run(self):
        """talk_world.Session.run, with a picture asked for outright now and then, and the picture among the things
        a question can find not told."""
        r, pick = self.r, self.pick
        while len(self.out) < self.n_turns:
            u = r.random()
            if u < tw.P_FILL:
                q, a = pick(tw.FILL)
                self.add(q, a, "fill", "fill")
                continue
            if r.random() < P_OUTRIGHT:
                p = pick(self.pool)
                self.add(pick(("Draw {p}.", "Please draw {p}.")).format(p=words(p)), strokes(p), "draw", "draw")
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
    """Whether a line names one of the held-back pictures."""
    return any(words(p) in q for p in HELD)


def encode(text):
    return _TABLE[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]


def decode(ids):
    return "".join(CHARS[i] if i < len(CHARS) else "~" for i in ids)


def reader(seed, n_chars, turns=PRACTICE_TURNS, spans=False):
    """talk_world.reader for this text. A reader numbered PRACTICE_FROM or higher is a practice reader and never
    meets a held-back picture. With spans=True also the replies: rows of (first character, one past the reply's
    closing newline, skill, kind of turn, known, changes, gap in turns, session, the picture is a held-back one)."""
    r = random.Random(seed)
    lo, hi = turns
    parts, rows, n, s = [], [], 0, 0
    while n < n_chars:
        sess = Session(r, lo + int(r.random() * (hi - lo + 1)), practice=seed >= PRACTICE_FROM)
        for q, a, skill, tk, known, changes, gap in sess.run():
            head = f"Q: {q}\nA: "
            start = n + len(head)
            end = start + len(a) + 1
            parts.append(head + a + "\n")
            n = end
            if spans and end <= n_chars:
                new = skill in ("picture", "draw") and tk != "tell" and tk != "change" and bool(known) \
                    and any(strokes(p) == a or words(p) in a for p in HELD)
                rows.append((start, end, SKILLS.index(skill), TURNS.index(tk), int(known), changes, gap, s, int(new)))
        parts.append("\n")
        n += 1
        s += 1
    ids = encode("".join(parts))[:n_chars]
    return (ids, np.array(rows, dtype=np.int64).reshape(-1, 9)) if spans else ids


def readers(seed, B, n_chars, turns=PRACTICE_TURNS, spans=False):
    """B readers' texts as one (B, n_chars) array; with spans=True also a list of B span arrays."""
    got = [reader(seed * 100003 + b, n_chars, turns, spans) for b in range(B)]
    if spans:
        return np.stack([g[0] for g in got]), [g[1] for g in got]
    return np.stack(got)


# ------------------------------------------------------------------------------------ an independent reading
_PIC = re.compile(r"a (small|big) (line|left corner|right corner|left hook|right hook|left square|right square|zigzag) "
                  r"going (right|up|left|down)")
_LEGS = {"line": "0", "left corner": "01", "right corner": "03", "left hook": "012", "right hook": "032",
         "left square": "0123", "right square": "0321", "zigzag": "0101"}


def _steps(m):
    """A picture's pen steps worked out from its three words, apart from strokes()."""
    n, turn = {"small": 3, "big": 6}[m[1]], "right up left down".split().index(m[3])
    return "".join("6842"[(int(h) + turn) % 4] * n for h in _LEGS[m[2]])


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
            if m and re.fullmatch(r"(?:My picture is|I want|No, my picture is|Actually, I want) .*\.", q):
                pic = m
                wants.append(f"Okay, your picture is {m[0]}.")
            elif m and re.fullmatch(r"(?:Please draw|Draw) .*\.", q):
                wants.append(_steps(m))
            elif q == "Draw my picture.":
                wants.append(_steps(pic) if pic else IDK)
            elif q in ("What is my picture?", "Which picture do I want?"):
                wants.append(f"Your picture is {pic[0]}." if pic else IDK)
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

    ids, sp = reader(11, 400_000, spans=True)
    text = decode(ids)
    say("1. every character of the text is in the character set, the text is the same when made twice, and the first "
        f"{len(tw.CHARS)} symbols are talk_world's own", int(ids.max()) < V - 1 and np.array_equal(ids, reader(11, 400_000))
        and CHARS[:len(tw.CHARS)] == tw.CHARS and V == tw.V + len(STEPS), f"{V} symbols, {len(ids):,} characters")
    whole = text[:text.rindex("\n\n")]
    pairs = reread(whole)
    bad = [(a, w) for a, w in pairs if a != w]
    say("2. an independent reading of the questions alone gives every reply in the text, drawings included",
        pairs and not bad, f"{len(pairs):,} turns" + (f"; first mismatch {bad[0]}" if bad else ""))
    cut = [text[a:b] for a, b, *_ in sp[:3000]]
    say("3. each recorded reply starts after 'A: ' and ends with its newline",
        all(text[a - 3:a] == "A: " and c.endswith("\n") and "\n" not in c[:-1] for (a, *_), c in zip(sp[:3000], cut)))
    drawn = sp[sp[:, 3] == TURNS.index("draw")]
    mem, out_ = drawn[drawn[:, 2] == SKILLS.index("picture")], drawn[drawn[:, 2] == SKILLS.index("draw")]
    all_steps = all(set(text[a:b - 1]) <= set(STEPS) for a, b, *_ in drawn)
    plain = sp[sp[:, 3] != TURNS.index("draw")]
    no_steps = not any(set(text[a:b - 1]) & set(STEPS) for a, b, *_ in plain[:5000])
    say("4. a drawing is pen steps and nothing else, no other reply holds a pen step, and drawings come both from "
        "what was told and from being asked outright", all_steps and no_steps and len(mem) > 150 and len(out_) > 150,
        f"{len(mem):,} drawn from what was told (gap up to {int(mem[:, 6].max())} turns, {int((mem[:, 5] > 0).sum()):,} "
        f"after a change), {len(out_):,} asked outright, of {len(sp):,} turns")
    lens = sorted({len(strokes(p)) for p in PICTURES})
    shapes_ok = len({strokes(p) for p in PICTURES}) == 64 and all(_steps(_PIC.search(words(p))) == strokes(p) for p in PICTURES)
    ends = {words(p): points(strokes(p))[-1] for p in PICTURES}
    say("5. the 64 pictures are 64 different runs of steps, the two ways of working them out agree, and a square ends "
        "where it began", shapes_ok and all(v == (0, 0) for k, v in ends.items() if "square" in k)
        and points("666888")[-1] == (3, 3) and sketch("66688") == ["      *", "      #", "o######"],
        f"{lens[0]} to {lens[-1]} steps")
    ids_p, sp_p = reader(PRACTICE_FROM + 5, 400_000, spans=True)
    text_p = decode(ids_p)
    held_words = [words(p) for p in HELD]
    held_steps = [strokes(p) for p in HELD]
    in_practice = sum(text_p.count(w) for w in held_words)
    in_test = sum(text.count(w) for w in held_words)
    drew_p = {text_p[a:b - 1] for a, b, *_ in sp_p[sp_p[:, 3] == TURNS.index("draw")]}
    each = all(any(SIZES[p[0]][0] in words(q) for q in PRACTISED) and sum(q[1] == p[1] for q in PRACTISED) >= 6
               and sum(q[2] == p[2] for q in PRACTISED) >= 12 for p in HELD)
    say("6. practice readers never meet a held-back picture, in words or as a drawing, test readers do, and every "
        "word of a held-back picture is practised in other pictures", in_practice == 0 and in_test > 50
        and not (drew_p & set(held_steps)) and int(sp[:, 8].sum()) > 30 and int(sp_p[:, 8].sum()) == 0 and each
        and len(HELD) == 8 and len({p[1] for p in HELD}) == 8,
        f"{in_test} namings in the test text, {int(sp[:, 8].sum())} test replies turn on a held-back picture")
    asks = sp[sp[:, 3] == 2]
    share = {SKILLS[k]: round(100 * float(np.mean(asks[:, 2] == k)), 1) for k in range(len(KINDS))}
    t_ids, t_sp = tw.reader(11, 400_000, spans=True)
    say("7. the rest of the text is still talk_world's: every thread is asked about, about a third of the turns are "
        "questions, and a turn is a little longer than talk_world's", min(share.values()) > 4
        and 0.22 < (len(asks) + len(mem)) / len(sp) < 0.45,
        f"questions by thread {share}; characters a turn {len(ids) / len(sp):.1f} (talk_world {len(t_ids) / len(t_sp):.1f})")
    ids_l, sp_l = reader(12, 200_000, LONG_TURNS, spans=True)
    X, S_ = readers(3, 4, 5000, spans=True)
    say("8. long sessions and several readers work as in talk_world", len(sp_l) > 1000 and X.shape == (4, 5000)
        and not np.array_equal(X[0], X[1]) and all(s.shape[1] == 9 and int(s[:, 1].max()) <= 5000 for s in S_))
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
    text = decode(reader(a.seed, 9000))
    for sess in text.split("\n\n")[:a.sessions]:
        for q, ans in re.findall(r"Q: (.*)\nA: (.*)", sess):
            print(f"Q: {q}\nA: {ans}")
            if ans and set(ans) <= set(STEPS):
                print("\n".join("        " + row for row in sketch(ans)))
        print()


if __name__ == "__main__":
    main()
