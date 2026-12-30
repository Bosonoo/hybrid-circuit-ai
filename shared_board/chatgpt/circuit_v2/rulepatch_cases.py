"""RULEPATCH. Balanced sparse exceptions to the fixed FACTORTABLE problems.

Only geometry and assigned labels are computed here. No model data or outcomes.
"""
from functools import cache
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_cases as initial
from factortable_cases import TABLES, STARTS, SAVES, COUNT, full, filehash, signature

PREFIX = "v2rulepatch30"
ARMS = ("left", "right", "left0", "right0")
TIMES = (8000, 32000)
OFFSET = 146100
IDS = tuple(range(COUNT))


def transversal(cells):
    """First exact cover of row, column, rule label by P taught triples.

    Choose a remaining constraint with fewest options (then axis and value)
    and branch in the original order of the practice panel. No restarts.
    """
    assert len(cells) == 300 and all(len(c) == 3 for c in cells)

    def fill(active, required):
        if not required:
            return ()
        buckets = {p: [] for p in required}
        for i in active:
            for key in enumerate(cells[i]):
                buckets[key].append(i)
        move = min(buckets, key=lambda p: (len(buckets[p]), p))
        for i in buckets[move]:
            used = set(enumerate(cells[i]))
            remaining = [j for j in active if used.isdisjoint(enumerate(cells[j]))]
            answer = fill(remaining, required-used)
            if answer is not None:
                return (i, *answer)
        return None

    answer = fill(range(len(cells)), {(a, i) for a in range(3) for i in IDS})
    if answer is None:
        raise ValueError("no balanced selection")
    assert len(answer) == COUNT
    for a in range(3):
        assert sorted(cells[i][a] for i in answer) == list(IDS)
    return tuple(sorted(answer))


@cache
def assignment(table):
    practice = full(table)[:300]
    index = transversal(practice)
    # Accept a whole pair or neither, giving a uniform ordered pair subject
    # to three different outputs at each selected cell. No retained proposals.
    gen = random.Random(table+OFFSET)
    for attempts in range(1, 10001):
        left = gen.sample(IDS, COUNT)
        right = gen.sample(IDS, COUNT)
        if all(len({practice[i][2], a, b}) == 3 for i, a, b in zip(index, left, right, strict=True)):
            return index, tuple(left), tuple(right), attempts
    raise RuntimeError("no two assignments in the specified budget")


def decks(which, arm, final=False):
    if arm not in ARMS:
        raise ValueError("invalid arm")
    panels = initial.decks(which, "rule", final)
    idx, left, right, _ = assignment(which)
    labels = dict(zip(idx, left if arm.startswith("left") else right, strict=True))
    orig = panels[0]
    panels[0] = [(i, j, labels.get(p, v)) for p, (i, j, v) in enumerate(orig)]
    assert sorted(c[2] for c in orig) == sorted(c[2] for c in panels[0])
    assert [i for i in range(300) if orig[i] != panels[0][i]] == list(idx)
    return panels


def order():
    jobs = [(table, seed, ARMS[(lap+j+k) % 4]) for lap in range(4)
            for j, seed in enumerate(STARTS) for k, table in enumerate(TABLES)]
    assert len(set(jobs)) == len(jobs) == 36
    return jobs


def name(table, seed, arm):
    if table not in TABLES or seed not in STARTS or arm not in ARMS:
        raise ValueError("invalid job")
    return f"{table}_{seed}_{arm}"


if __name__ == "__main__":
    for which in TABLES:
        idx, a, b, tries = assignment(which)
        print(which, tries, signature(assignment(which)))
        print("cells", *idx)
        print("cyclic", *(full(which)[j][2] for j in idx))
        print("left", *a)
        print("right", *b)
        print("panels", signature([decks(which, arm, True) for arm in ARMS]))
