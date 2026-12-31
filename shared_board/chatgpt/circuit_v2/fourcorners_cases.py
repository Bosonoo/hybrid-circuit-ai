"""FOURCORNERS. Matched training views, source masks and geometry.

All indices in this module are zero based. No trained models are needed.
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_cases as old
from factortable_cases import COUNT, filehash, signature
from factortable_layout import mask
import rulepatchr_cases as parent
from rulepatchr_cases import ARMS, SAVES, TIMES, covers, private, reverse_mask

KEY = "cd93769b2a14193c1fb32508007d1d1c00262e92"
PREFIX = "v2fourcorners31"
UNIVERSE = tuple(range(COUNT))


def seed(kind, i):
    return int(sha256(f"{KEY}/{kind}/{i}".encode("ascii")).hexdigest()[:8], 16)


def sites(block):
    r, s, c, d = block[:4]
    return (r, c), (r, d), (s, c), (s, d)


def rectangles(cells, i):
    available = {(r, c): y for r, c, y in cells}
    pairs = tuple(combinations(UNIVERSE, 2))
    blocks = [row + col for row in pairs for col in pairs
              if all(p in available for p in sites(row + col))]
    random.Random(seed("block", i)).shuffle(blocks)
    answer, rows, cols = [], set(), set()
    for block in blocks:
        r, s, c, d = block
        if rows.intersection((r, s)) or cols.intersection((c, d)):
            continue
        answer.append(block)
        rows.update((r, s))
        cols.update((c, d))
        if len(answer) == 6:
            break
    if len(answer) < 6:
        return ()
    g = random.Random(seed("label", i))
    labels, used = [], set()
    for block in answer:
        clean = {available[p] for p in sites(block)}
        a, b = g.sample(sorted(set(UNIVERSE) - clean - used), 2)
        used.update((a, b))
        labels.append(block + (a, b))
    return tuple(labels)


def select(initial):
    tables, skip, blocks = [], [], {}
    for i, t in enumerate(initial.TABLES):
        cells = initial.full(t)
        if not covers(cells[300:415]):
            skip.append((i, t, "no perfect matching"))
            continue
        group = rectangles(cells[:300], i)
        if not group:
            skip.append((i, t, "fewer than six disjoint blocks"))
            continue
        blocks[t] = group
        tables.append(t)
        if len(tables) == 3:
            return tuple(tables), tuple(skip), blocks
    raise ValueError("insufficient draws")


initial = private("factortable_cases")
initial.TABLES = tuple(seed("table", i) for i in range(100))
STARTS = tuple(seed("start", i) for i in range(3))
TABLES, SKIPS, BLOCKS = select(initial)
assert len(set(STARTS + TABLES + old.TABLES + old.STARTS + parent.STARTS + parent.TABLES)) == 18
initial.TABLES, initial.STARTS = TABLES, STARTS
full = initial.full
variant = private("rulepatch_cases")
variant.TABLES, variant.STARTS = TABLES, STARTS
order, name = variant.order, variant.name


@cache
def assignment(table):
    cells = full(table)[:300]
    index = {(r, c): j for j, (r, c, y) in enumerate(cells)}
    left, right, groups = {}, {}, []
    for block in BLOCKS[table]:
        aa, bb = block[4:]
        pos = tuple(index[p] for p in sites(block))
        groups.append(pos)
        for j, x, y in zip(pos, (aa, bb, bb, aa), (bb, aa, aa, bb), strict=True):
            assert len({cells[j][2], x, y}) == 3
            left[j], right[j] = x, y
    idx = tuple(sorted(left))
    assert len(idx) == 24
    return idx, tuple(left[j] for j in idx), tuple(right[j] for j in idx), tuple(groups)


def margins(cells):
    return tuple(Counter((t[i], t[j]) for t in cells) for i, j in combinations(range(3), 2))


def decks(which, arm, final=False):
    if arm not in ARMS:
        raise ValueError("invalid arm")
    panels = initial.decks(which, "rule", final)
    index, left, right, _ = assignment(which)
    versions = []
    for answers in (left, right):
        chosen = dict(zip(index, answers, strict=True))
        edit = [(r, c, chosen.get(i, y)) for i, (r, c, y) in enumerate(panels[0])]
        assert [i for i in range(300) if panels[0][i] != edit[i]] == list(index)
        versions.append(edit)
    assert margins(versions[0]) == margins(versions[1])
    panels[0] = versions[int(arm.startswith("right"))]
    return panels


def principal_masks():
    out = parent.principal_masks()
    out["lower"] = mask([j < 64 for j in range(128)])
    out["outer"] = mask([j < 32 or j >= 96 for j in range(128)])
    assert len(set(out.values()) | {reverse_mask(s) for s in out.values()}) == 22
    return out


@cache
def design():
    return tuple((t, BLOCKS[t], signature(assignment(t)),
                  signature([decks(t, a, True) for a in ARMS])) for t in TABLES)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print("Skipped", SKIPS)
    print("Starts", STARTS)
    print("Mask digest", signature(principal_masks()))
    for t, blocks, assign, decks_hash in design():
        i = next(j for j in range(100) if seed("table", j) == t)
        print("Draw", i, t, seed("block", i), seed("label", i))
        for block, group in zip(blocks, assignment(t)[3], strict=True):
            print(*block, "practice", *group)
        print("Assignment", assign)
        print("Decks", decks_hash)
    print("Design digest", signature(design()))
