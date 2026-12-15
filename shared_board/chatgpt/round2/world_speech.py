"""CL1's text: short typed conversations about a small world, made by rule (15 December 2026).

No teacher model and no downloaded text. A session is a run of turns, "Q: ...\\nA: ...\\n", and ends with an empty
line. The person tells things, changes things and asks about them; every reply follows from what the session has
said so far, so a reply is either exactly right or it is not. Nothing told in one session holds in the next.

What a session can hold (its "threads"):
  fact    things about the person: the names of their dog, cat, sister, brother, friend and teacher, their favourite
          colour and food, where they live. Told, sometimes after the companion asks ("I have a dog." "What is your
          dog's name?" "Rex."), corrected ("No, ..."), and asked about.
  cups    a ball under one of three cups (left, middle, right), and swaps of two cups: the cups game, in words.
  place   who is in which room, and who goes where.
  count   how many of a thing the person has, after getting some and losing some.
  light   a light that is on or off, and a switch that is pressed.
and turns of plain politeness ("Hello." "Hello!") that say nothing about the world.
A question about something the session has not told is answered "I don't know.".

usage (from lane_bench/):
  python -I -B -u talk_world.py check
  python -I -B -u talk_world.py show [--seed 1] [--sessions 2]
"""
import argparse
import random
import re
import sys

import numpy as np

LOW = "abcdefghijklmnopqrstuvwxyz"
CHARS = "\n " + LOW + LOW.upper() + ".,?!':"
V = len(CHARS) + 1                                           # one spare slot, never used: 'any other character'
_TABLE = np.full(256, V - 1, dtype=np.uint8)
for _i, _c in enumerate(CHARS):
    _TABLE[ord(_c)] = _i

NAMES = ("Rex Max Bella Lucy Daisy Milo Rosie Oscar Ruby Teddy Molly Coco Jack Lily Toby Sam Ben Mia Leo Emma Noah Ava "
         "Zoe Amy Anna Alice Ivy Hugo Evie Nora Ada Ellie Lola Fred Penny Gus Pearl Ned Ted Dora").split()
COLOURS = "red blue green yellow orange purple pink brown black white".split()
FOODS = "pizza pasta pancakes noodles sushi waffles muffins cookies bananas grapes cherries carrots peas chips soup toast".split()
TOWNS = "Tamworth Dubbo Parkes Bathurst Albury Armidale Ballina Broome Cairns Darwin Hobart Perth Sydney Canberra Mildura Mackay".split()
ROOMS = "kitchen garden bedroom bathroom hall attic cellar shed yard park shop school".split()
THINGS = (("apple", "apples"), ("book", "books"), ("coin", "coins"), ("marble", "marbles"), ("pen", "pens"),
          ("shell", "shells"), ("stamp", "stamps"), ("card", "cards"))
NUM = "no one two three four five six seven eight nine ten".split()
SIDES = ("left", "middle", "right")
PAIRS = ((0, 1), (1, 2), (0, 2))
NAME_SLOTS = ("dog", "cat", "sister", "brother", "friend", "teacher")
SLOTS = {s: dict(pool=NAMES, tell=(f"My {s}'s name is {{v}}.", f"My {s} is called {{v}}."),
                 ask=(f"What is my {s}'s name?", f"What is my {s} called?"), ans=f"our {s}'s name is {{v}}.")
         for s in NAME_SLOTS}
SLOTS["colour"] = dict(pool=COLOURS, tell=("My favourite colour is {v}.", "I like {v} best."),
                       ask=("What is my favourite colour?", "Which colour do I like best?"),
                       ans="our favourite colour is {v}.")
SLOTS["food"] = dict(pool=FOODS, tell=("My favourite food is {v}.", "I love {v}."),
                     ask=("What is my favourite food?", "Which food do I love?"), ans="our favourite food is {v}.")
SLOTS["town"] = dict(pool=TOWNS, tell=("I live in {v}.", "My home is in {v}."),
                     ask=("Where do I live?", "Where is my home?"), ans="ou live in {v}.")
SLOT_NAMES = tuple(SLOTS)
IDK = "I don't know."
FILL = (("Hello.", "Hello!"), ("Hi.", "Hello!"), ("How are you?", "I am well, thank you."),
        ("Thank you.", "You are welcome."), ("Good morning.", "Good morning!"), ("Good night.", "Good night!"))
KINDS = ("fact", "cups", "place", "count", "light")
SKILLS = KINDS + ("fill",)
P_FILL, P_ASK, P_UNTOLD, P_ASKBACK, P_CHANGE = 0.10, 0.36, 0.10, 0.25, 0.60
PRACTICE_TURNS, LONG_TURNS = (6, 20), (30, 48)


def lower_first(s):
    return s if s.startswith("I ") else s[0].lower() + s[1:]


def things(n, k):
    """'no apples', 'one apple', 'two apples'."""
    return f"{NUM[n]} {THINGS[k][0] if n == 1 else THINGS[k][1]}"


class Session:
    """One session's world. Each item's record is [value, changes since it was first told, turn of its last telling
    or change]."""

    def __init__(self, r, turns):
        self.r, self.n_turns = r, turns
        pick = lambda seq: seq[int(r.random() * len(seq))]  # noqa: E731
        self.pick = pick
        kinds = list(KINDS)
        r_shuffle(r, kinds)
        self.kinds = kinds[:2 + int(r.random() * 3)]         # two to four threads
        slots, names, th = list(SLOT_NAMES), list(NAMES), list(range(len(THINGS)))
        r_shuffle(r, slots), r_shuffle(r, names), r_shuffle(r, th)
        self.slots = slots[:1 + int(r.random() * 3)]         # one to three facts
        self.who = names[:1 + int(r.random() * 2)]           # one or two who move about
        self.what = th[:1 + int(r.random() * 2)]             # one or two things counted
        self.fact, self.place, self.count = {}, {}, {}
        self.cups = self.light = None
        self.out = []                                        # (question, reply, skill, kind of turn, known, changes, gap)

    # ---- the items a thread can speak of, told or not
    def items(self, kind):
        return {"fact": self.slots, "place": self.who, "count": self.what, "cups": [0], "light": [0]}[kind]

    def record(self, kind, item):
        if kind == "fact":
            return self.fact.get(item)
        if kind == "place":
            return self.place.get(item)
        if kind == "count":
            return self.count.get(item)
        return self.cups if kind == "cups" else self.light

    def put(self, kind, item, rec):
        if kind == "fact":
            self.fact[item] = rec
        elif kind == "place":
            self.place[item] = rec
        elif kind == "count":
            self.count[item] = rec
        elif kind == "cups":
            self.cups = rec
        else:
            self.light = rec

    # ---- the three kinds of turn
    def add(self, q, a, skill, turn_kind, known=True, changes=0, gap=0):
        self.out.append((q, a, skill, turn_kind, known, changes, gap))

    def tell(self, kind, item):
        r, pick, t = self.r, self.pick, len(self.out)
        if kind == "fact":
            S = SLOTS[item]
            v = pick(S["pool"])
            echo = "Okay, y" + S["ans"].format(v=v)
            if item in NAME_SLOTS and r.random() < P_ASKBACK and t + 2 <= self.n_turns:
                self.add(f"I have a {item}.", f"What is your {item}'s name?", "fact", "tell")
                self.add(f"{v}.", echo, "fact", "tell")
            else:
                self.add(pick(S["tell"]).format(v=v), echo, "fact", "tell")
            self.put(kind, item, [v, 0, len(self.out) - 1])
            return
        if kind == "cups":
            p = int(r.random() * 3)
            q = pick(("I put the ball under the {s} cup.", "The ball is under the {s} cup.")).format(s=SIDES[p])
            self.add(q, f"Okay, the ball is under the {SIDES[p]} cup.", "cups", "tell")
            v = p
        elif kind == "place":
            v = pick(ROOMS)
            self.add(f"{item} is in the {v}.", f"Okay, {item} is in the {v}.", "place", "tell")
        elif kind == "count":
            v = int(r.random() * 9)                          # none to eight at the start
            self.add(f"I have {things(v, item)}.", f"Okay, you have {things(v, item)}.", "count", "tell")
        else:
            v = r.random() < 0.5
            w = "on" if v else "off"
            self.add(f"The light is {w}.", f"Okay, the light is {w}.", "light", "tell")
        self.put(kind, item, [v, 0, t])

    def change(self, kind, item):
        r, pick, t = self.r, self.pick, len(self.out)
        rec = self.record(kind, item)
        if kind == "fact":
            S = SLOTS[item]
            v = pick(S["pool"])
            while v == rec[0]:
                v = pick(S["pool"])
            q = pick(("No, ", "Actually, ")) + lower_first(pick(S["tell"]).format(v=v))
            self.add(q, "Okay, y" + S["ans"].format(v=v), "fact", "change")
        elif kind == "cups":
            a, b = PAIRS[int(r.random() * 3)]
            v = b if rec[0] == a else a if rec[0] == b else rec[0]
            if r.random() < 0.5:
                a, b = b, a
            q = pick(("I swap the {a} cup and the {b} cup.", "I switch the {a} cup and the {b} cup."))
            self.add(q.format(a=SIDES[a], b=SIDES[b]), "Okay.", "cups", "change")
        elif kind == "place":
            v = pick(ROOMS)
            while v == rec[0]:
                v = pick(ROOMS)
            self.add(pick(("{n} goes to the {v}.", "{n} walks to the {v}.")).format(n=item, v=v), "Okay.", "place", "change")
        elif kind == "count":
            d = pick([d for d in (1, 2, -1, -2) if 0 <= rec[0] + d <= 10])
            v = rec[0] + d
            if d > 0:
                q = f"I get {NUM[d]} more {THINGS[item][d != 1]}."
            else:
                q = pick(("I lose {x}.", "I give away {x}.")).format(x=things(-d, item))
            self.add(q, "Okay.", "count", "change")
        else:
            v = not rec[0]
            self.add(pick(("I press the switch.", "I flip the switch.")), "Okay.", "light", "change")
        self.put(kind, item, [v, rec[1] + 1, t])

    def ask(self, kind, item):
        pick, t = self.pick, len(self.out)
        rec = self.record(kind, item)
        if kind == "fact":
            q = pick(SLOTS[item]["ask"])
            a = "Y" + SLOTS[item]["ans"].format(v=rec[0]) if rec else IDK
        elif kind == "cups":
            q = pick(("Where is the ball?", "Which cup is the ball under?"))
            a = f"The ball is under the {SIDES[rec[0]]} cup." if rec else IDK
        elif kind == "place":
            q = f"Where is {item}?"
            a = f"{item} is in the {rec[0]}." if rec else IDK
        elif kind == "count":
            q = f"How many {THINGS[item][1]} do I have?"
            a = f"You have {things(rec[0], item)}." if rec else IDK
        else:
            want = pick(("on", "off"))
            q = f"Is the light {want}?"
            if rec:
                now = "on" if rec[0] else "off"
                a = f"{'Yes' if now == want else 'No'}, the light is {now}."
            else:
                a = IDK
        if rec:
            self.add(q, a, kind, "ask", True, rec[1], t - rec[2])
        else:
            self.add(q, a, kind, "ask", False, 0, 0)

    def run(self):
        r, pick = self.r, self.pick
        while len(self.out) < self.n_turns:
            u = r.random()
            if u < P_FILL:
                q, a = pick(FILL)
                self.add(q, a, "fill", "fill")
                continue
            told = [(k, i) for k in self.kinds for i in self.items(k) if self.record(k, i)]
            if u < P_FILL + P_ASK:
                if told and r.random() >= P_UNTOLD:
                    self.ask(*pick(told))
                else:                                        # something this session has not told, of any kind
                    kind = pick(KINDS)
                    cand = {"fact": SLOT_NAMES, "place": NAMES, "count": range(len(THINGS)), "cups": [0],
                            "light": [0]}[kind]
                    untold = [i for i in cand if not self.record(kind, i)]
                    if untold:
                        self.ask(kind, pick(untold))
                continue
            fresh = [(k, i) for k in self.kinds for i in self.items(k) if not self.record(k, i)]
            if told and (not fresh or r.random() < P_CHANGE):
                self.change(*pick(told))                     # something already told changes
            else:
                self.tell(*pick(fresh))
        return self.out


def r_shuffle(r, seq):
    """Fisher-Yates from random() alone, so the text is the same on every Python."""
    for i in range(len(seq) - 1, 0, -1):
        j = int(r.random() * (i + 1))
        seq[i], seq[j] = seq[j], seq[i]


def encode(text):
    return _TABLE[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]


def decode(ids):
    return "".join(CHARS[i] if i < len(CHARS) else "~" for i in ids)


def reader(seed, n_chars, turns=PRACTICE_TURNS, spans=False):
    """One reader's text: whole sessions one after another until there are n_chars characters, then cut to n_chars.
    With spans=True also the replies: rows of (first character, one past the reply's closing newline, skill,
    kind of turn, known, changes, gap in turns, session), for replies that lie wholly inside the text."""
    r = random.Random(seed)
    lo, hi = turns
    parts, rows, n, s = [], [], 0, 0
    while n < n_chars:
        for q, a, skill, tk, known, changes, gap in Session(r, lo + int(r.random() * (hi - lo + 1))).run():
            head = f"Q: {q}\nA: "
            start = n + len(head)
            end = start + len(a) + 1
            parts.append(head + a + "\n")
            n = end
            if spans and end <= n_chars:
                rows.append((start, end, SKILLS.index(skill), ("tell", "change", "ask", "fill").index(tk), int(known),
                             changes, gap, s))
        parts.append("\n")
        n += 1
        s += 1
    ids = encode("".join(parts))[:n_chars]
    return (ids, np.array(rows, dtype=np.int64)) if spans else ids


def readers(seed, B, n_chars, turns=PRACTICE_TURNS, spans=False):
    """B readers' texts as one (B, n_chars) array; with spans=True also a list of B span arrays."""
    got = [reader(seed * 100003 + b, n_chars, turns, spans) for b in range(B)]
    if spans:
        return np.stack([g[0] for g in got]), [g[1] for g in got]
    return np.stack(got)


# ------------------------------------------------------------------------------------ an independent reading
def reread(text):
    """Work every reply out again from the questions alone, with patterns written apart from the generator. Returns
    the list of (reply in the text, reply worked out here) for every turn of every session."""
    out = []
    for sess in text.split("\n\n"):
        fact, place, count, cups, light, pending = {}, {}, {}, None, None, None
        for q, a in re.findall(r"Q: (.*)\nA: (.*)", sess):
            body = re.sub(r"^(No|Actually), ", "", q)
            body = body[0].upper() + body[1:]
            want = None
            m = re.fullmatch(r"I have a (\w+)\.", q)
            if m:
                pending, want = m[1], f"What is your {m[1]}'s name?"
            elif pending and re.fullmatch(r"\w+\.", q):
                fact[pending] = q[:-1]
                want, pending = f"Okay, your {pending}'s name is {q[:-1]}.", None
            elif (m := re.fullmatch(r"My (\w+)(?:'s name is| is called) (\w+)\.", body)):
                fact[m[1]] = m[2]
                want = f"Okay, your {m[1]}'s name is {m[2]}."
            elif (m := re.fullmatch(r"(?:My favourite colour is|I like) (\w+?)(?: best)?\.", body)) and m[1] in COLOURS:
                fact["colour"] = m[1]
                want = f"Okay, your favourite colour is {m[1]}."
            elif (m := re.fullmatch(r"(?:My favourite food is|I love) (\w+)\.", body)):
                fact["food"] = m[1]
                want = f"Okay, your favourite food is {m[1]}."
            elif (m := re.fullmatch(r"(?:I live in|My home is in) (\w+)\.", body)):
                fact["town"] = m[1]
                want = f"Okay, you live in {m[1]}."
            elif (m := re.fullmatch(r"What is my (\w+)(?:'s name| called)\?", q)):
                want = f"Your {m[1]}'s name is {fact[m[1]]}." if m[1] in fact else IDK
            elif q in ("What is my favourite colour?", "Which colour do I like best?"):
                want = f"Your favourite colour is {fact['colour']}." if "colour" in fact else IDK
            elif q in ("What is my favourite food?", "Which food do I love?"):
                want = f"Your favourite food is {fact['food']}." if "food" in fact else IDK
            elif q in ("Where do I live?", "Where is my home?"):
                want = f"You live in {fact['town']}." if "town" in fact else IDK
            elif (m := re.fullmatch(r"(?:I put the ball|The ball is) under the (\w+) cup\.", q)):
                cups, want = m[1], f"Okay, the ball is under the {m[1]} cup."
            elif (m := re.fullmatch(r"I (?:swap|switch) the (\w+) cup and the (\w+) cup\.", q)):
                cups = m[2] if cups == m[1] else m[1] if cups == m[2] else cups
                want = "Okay."
            elif q in ("Where is the ball?", "Which cup is the ball under?"):
                want = f"The ball is under the {cups} cup." if cups else IDK
            elif (m := re.fullmatch(r"(\w+) is in the (\w+)\.", q)):
                place[m[1]], want = m[2], f"Okay, {m[1]} is in the {m[2]}."
            elif (m := re.fullmatch(r"(\w+) (?:goes|walks) to the (\w+)\.", q)):
                place[m[1]], want = m[2], "Okay."
            elif (m := re.fullmatch(r"Where is (\w+)\?", q)):
                want = f"{m[1]} is in the {place[m[1]]}." if m[1] in place else IDK
            elif (m := re.fullmatch(r"I have (\w+) (\w+)\.", q)):
                key = m[2] if m[2].endswith("s") else m[2] + "s"
                count[key], want = NUM.index(m[1]), f"Okay, you have {m[1]} {m[2]}."
            elif (m := re.fullmatch(r"I get (\w+) more (\w+)\.", q)):
                key = m[2] if m[2].endswith("s") else m[2] + "s"
                count[key] += NUM.index(m[1])
                want = "Okay."
            elif (m := re.fullmatch(r"I (?:lose|give away) (\w+) (\w+)\.", q)):
                key = m[2] if m[2].endswith("s") else m[2] + "s"
                count[key] -= NUM.index(m[1])
                want = "Okay."
            elif (m := re.fullmatch(r"How many (\w+) do I have\?", q)):
                if m[1] in count:
                    c = count[m[1]]
                    want = f"You have {NUM[c]} {m[1][:-1] if c == 1 else m[1]}."
                else:
                    want = IDK
            elif (m := re.fullmatch(r"The light is (on|off)\.", q)):
                light, want = m[1], f"Okay, the light is {m[1]}."
            elif q in ("I press the switch.", "I flip the switch."):
                light, want = ("off" if light == "on" else "on"), "Okay."
            elif (m := re.fullmatch(r"Is the light (on|off)\?", q)):
                want = f"{'Yes' if light == m[1] else 'No'}, the light is {light}." if light else IDK
            else:
                want = dict(FILL).get(q)
            out.append((a, want))
    return out


def check():
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAILED'}] {label}" + (f": {note}" if note else ""), flush=True)

    ids, sp = reader(11, 400_000, spans=True)
    text = decode(ids)
    say("1. every character of the text is in the character set, and the text is the same when made twice",
        int(ids.max()) < V - 1 and np.array_equal(ids, reader(11, 400_000)), f"{V} symbols, {len(ids):,} characters")
    whole = text[:text.rindex("\n\n")]
    pairs = reread(whole)
    bad = [(a, w) for a, w in pairs if a != w]
    say("2. an independent reading of the questions alone gives every reply in the text", pairs and not bad,
        f"{len(pairs):,} turns" + (f"; first mismatch {bad[0]}" if bad else ""))
    cut = [text[a:b] for a, b, *_ in sp[:2000]]
    say("3. each recorded reply starts after 'A: ' and ends with its newline",
        all(text[a - 3:a] == "A: " and c.endswith("\n") and "\n" not in c[:-1] for (a, *_), c in zip(sp[:2000], cut)))
    asks = sp[sp[:, 3] == 2]
    share = {SKILLS[k]: round(100 * float(np.mean(asks[:, 2] == k)), 1) for k in range(len(KINDS))}
    say("4. questions are about a third of the turns, every thread is asked about, between one question in eight and "
        "one in three is about something not told, and changes and gaps vary",
        0.25 < len(asks) / len(sp) < 0.45 and min(share.values()) > 8 and 0.12 < 1 - asks[:, 4].mean() < 0.34
        and asks[:, 5].max() >= 6 and asks[:, 6].max() >= 10,
        f"{len(asks):,} questions of {len(sp):,} turns; by thread {share}; not told {100 * (1 - asks[:, 4].mean()):.1f}%; "
        f"changes up to {asks[:, 5].max()}, gap up to {asks[:, 6].max()} turns")
    ids_l, sp_l = reader(12, 400_000, LONG_TURNS, spans=True)
    al = sp_l[sp_l[:, 3] == 2]
    sess = np.bincount(sp[:, 7])[:-1]
    sess_l = np.bincount(sp_l[:, 7])[:-1]
    say("5. practice sessions have 6 to 20 turns and long sessions 30 to 48; the long ones bring more changes and "
        "longer gaps", sess.min() >= 6 and sess.max() <= 20 and sess_l.min() >= 30 and sess_l.max() <= 48
        and al[:, 5].mean() > asks[:, 5].mean() and al[:, 6].mean() > asks[:, 6].mean(),
        f"turns a session {sess.mean():.1f} and {sess_l.mean():.1f}; characters a turn {len(ids) / len(sp):.1f}; mean "
        f"changes {asks[:, 5].mean():.2f} and {al[:, 5].mean():.2f}; mean gap {asks[:, 6].mean():.2f} and "
        f"{al[:, 6].mean():.2f} turns")
    X, S = readers(3, 4, 5000, spans=True)
    say("6. readers differ from one another, and a reader's spans lie inside its text",
        X.shape == (4, 5000) and not np.array_equal(X[0], X[1]) and all(int(s[:, 1].max()) <= 5000 for s in S))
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
    text = decode(reader(a.seed, 6000))
    print("\n\n".join(text.split("\n\n")[:a.sessions]))


if __name__ == "__main__":
    main()
