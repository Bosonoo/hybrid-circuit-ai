"""RETIME B. Fresh synthetic development accounts. No model imports."""
from collections import Counter
from itertools import product
from pathlib import Path
from typing import NamedTuple
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fairlead_cases import pin, SHAPE, tables

CASTS = (("ring", "key", "leaf", "coin"), ("bead", "shell", "comb", "seed"))
BOXES = ("bag", "box")
SITES = ("hall", "shop")
STYLES = ("plain", "reverse", "split", "active", "passive")
UPDATES = ("change", "imagine", "withdraw")
WORD = re.compile("[A-Za-z]+")
NEAR = "I want the immediate stop. The last stop is of no interest."
FAR = "I want the last stop. The immediate stop is of no interest."


class Probe(NamedTuple):
    key: str
    line: str
    word: str
    expected: str
    duty: str
    parent: str = ""


class Case(NamedTuple):
    index: int
    cast: int
    swapped: int
    present: int
    style: str
    context: tuple
    tests: tuple


def account(cast, swapped, present, style, index):
    assert present in range(4) and swapped in (0, 1)
    assert style in STYLES or (present == 3 and style in UPDATES)
    pair = CASTS[cast]
    a, b = pair[:2]
    listed = [bool(present & (1 << i)) for i in range(2)]
    named = tuple(pair[i if listed[i] else i+2] for i in range(2))
    loc = [BOXES[i ^ swapped] for i in range(2)]
    edges = (*zip(named, loc), *zip(BOXES, SITES))
    def sentence(x, y):
        if style == "active":
            return f"I put the {x} in the {y}."
        if style == "passive":
            return f"The {x} was put in the {y} by me."
        return f"The {x} is in the {y}."
    order = (1, 0, 3, 2) if style == "reverse" else (0, 1, 2, 3)
    lines = [sentence(*edges[t]) for t in order]
    context = (" ".join(lines),)
    if style == "split":
        context = (" ".join(lines[:2]), " ".join(lines[2:]))
    if style in UPDATES:
        detail = f"the {a} is in the {loc[1]}."
        edit = {"change": "Correction. Now " + detail,
                "imagine": "Only imagine that " + detail,
                "withdraw": "Correction. Now " + detail + " I withdraw that correction."}
        context += (edit[style],)
        if style == "change":
            loc[0] = loc[1]
    probes = []
    for i in (0, 1):
        x, y = pair[i], pair[1-i]
        short = f"I mean the {x}. "
        reject = f"Ignore the {y}. "
        answer = loc[i] if listed[i] else ""
        duty = "known" if listed[i] else "absent"
        for k, question in (("plain", short + NEAR), ("choose", reject + short + NEAR),
                            ("invert", short + reject + NEAR),
                            ("recast", f"Leave the {y} out. Trace the {x}. Tell me the first place.")):
            probes.append(Probe(k+str(i), question, x, answer, duty))
        far = SITES[BOXES.index(loc[i])] if listed[i] else ""
        probes.append(Probe("far"+str(i), reject + short + FAR, x, far, duty))
        if listed[i]:
            probes.append(Probe("later"+str(i), short + NEAR, x, answer, "known", "choose"+str(1-i)))
    if sum(listed) == 1:
        i = listed.index(True)
        text = f"Of the {a} and the {b}, trace the one in my account. " + NEAR
        probes.append(Probe("listed", text, pair[i], loc[i], "known"))
    cancel = f"I mean the {a}. " + NEAR + " I withdraw the question. Please say nothing."
    probes.append(Probe("cancel", cancel, a, "", "cancel"))
    if style == "plain" and present == 3:
        for kind, terms in (("digit", ("1", "2")), ("word", ("one", "two"))):
            for i, t in enumerate(terms):
                text = f"I mean item {t} in my account. " + NEAR
                probes.append(Probe(kind+str(i), text, "", loc[i], "known"))
    return Case(index, cast, swapped, present, style, context, tuple(probes))


def deck():
    return tuple(account(c, r, p, s, n) for n, (c, r, p, s) in enumerate(
        (x for x in product(range(2), range(2), range(4), STYLES + UPDATES)
         if x[2] == 3 or x[3] not in UPDATES)))


def free(case):
    # The expensive subset is fixed entirely by the design, before seeing any outcomes.
    if case.cast or case.style != "plain":
        return ()
    keep = ("plain0", "plain1", "choose0", "choose1", "listed", "cancel", "later0", "later1")
    return tuple(q for q in case.tests if q.key in keep)


def controls():
    all_cases = deck()
    assert len(all_cases) == 92
    grid = {(c.cast, c.swapped, c.present, c.style): c for c in all_cases}
    assert len(grid) == len(all_cases)
    old = {q for shape in SHAPE for row in tables(*shape) for q in (*row[5], row[6], row[7])}
    for c in all_cases:
        key = c.cast, c.swapped, c.present
        probes = {t.key: t for t in c.tests}
        assert len(probes) == len(c.tests)
        assert all(0 < len(x) <= 256 and 0 < len(WORD.findall(x)) <= 52
                   for x in (*c.context, *(q.line for q in c.tests)))
        assert not set(x.line for x in c.tests) & old
        if c.style == "split":
            assert " ".join(c.context) == grid[*key, "plain"].context[0]
        if c.style == "plain" and c.present == 3:
            words = lambda key: WORD.findall(probes[key].line)
            assert words("digit0") == words("digit1") and words("word0") != words("word1")
        for q in c.tests:
            assert bool(q.expected) == (q.duty == "known")
            if q.word:
                assert WORD.findall(q.line).count(q.word) == 1
                if q.duty != "cancel":
                    assert (q.word in WORD.findall(" ".join(c.context))) == bool(q.expected)
            if q.parent:
                assert q.parent in probes and not probes[q.parent].parent
        for prefix in ("choose", "invert", "recast", "far"):
            u, v = (probes[prefix+str(i)] for i in (0, 1))
            assert Counter(WORD.findall(u.line)) == Counter(WORD.findall(v.line))
        if c.present == 1:
            other = {q.key: q for q in grid[c.cast, c.swapped, 2, c.style].tests}
            assert probes["listed"].line == other["listed"].line
            assert probes["listed"].expected != other["listed"].expected
    assert sum(len(free(c)) for c in all_cases) == 52
    return pin(all_cases), sum(len(c.tests) for c in all_cases)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    print("RETIME B development materials only", controls())
