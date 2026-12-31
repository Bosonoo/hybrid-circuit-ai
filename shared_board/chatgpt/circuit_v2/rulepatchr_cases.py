"""RULEPATCHR. Frozen tables, masks and balance checks. No model inputs on disk."""
from functools import cache
from hashlib import sha256
import importlib.util
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_cases as old
import factortable_layout as layout
from factortable_cases import COUNT, filehash, signature
from rulepatch_cases import transversal, ARMS

KEY = "b6394d5ee26939866882e90a10b833a514097f67"
PREFIX = "v2rulepatchr31"
SAVES = old.SAVES[:6]
TIMES = (8000,)


def seed(kind, i):
    return int(sha256(f"{KEY}/{kind}/{i}".encode("ascii")).hexdigest()[:8], 16)


def private(name):
    """Re-use the published generators without changing imported module state."""
    spec = importlib.util.spec_from_file_location("_rpr_" + name, HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def covers(cells):
    # Row-augmenting paths test only for existence, without model activations.
    incident = [[j for row, j, _ in cells if row == i] for i in range(COUNT)]
    owner = {}

    def extend(i, seen):
        for j in incident[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or extend(owner[j], seen):
                owner[j] = i
                return True
        return False

    return all(extend(i, set()) for i in range(COUNT))


def select(initial):
    tables, skips = [], []
    for i, table in enumerate(initial.TABLES):
        cells = initial.full(table)
        why = []
        try:
            transversal(cells[:300])
        except ValueError as e:
            if str(e) != "no balanced selection":
                raise
            why.append("no balanced selection")
        if not covers(cells[300:415]):
            why.append("no source matching")
        if why:
            skips.append((i, table, ", ".join(why)))
        else:
            tables.append(table)
            if len(tables) == 3:
                return tuple(tables), tuple(skips)
    raise RuntimeError("not enough eligible tables")


initial = private("factortable_cases")
initial.TABLES = tuple(seed("table", i) for i in range(100))
STARTS = tuple(seed("start", i) for i in range(3))
TABLES, SKIPS = select(initial)
assert len(set(STARTS + TABLES + old.STARTS + old.TABLES)) == 12
initial.TABLES, initial.STARTS = TABLES, STARTS
variant = private("rulepatch_cases")
variant.initial = initial
variant.full = initial.full
variant.TABLES, variant.STARTS = TABLES, STARTS
full = initial.full
assignment, decks, name, order = variant.assignment, variant.decks, variant.name, variant.order


def reverse_mask(bits):
    return bits.translate(str.maketrans("ab", "ba"))


def principal_masks():
    out = layout.fixed()
    for i in range(7):
        group = set(random.Random(seed("mask", i)).sample(range(128), 128)[:64])
        out["cut" + str(i+1)] = layout.mask([v in group for v in range(128)])
    assert len(set(out.values()) | {reverse_mask(s) for s in out.values()}) == 18
    return out


@cache
def design():
    return tuple((t, assignment(t)[-1], signature(assignment(t)),
                  signature([decks(t, a, True) for a in ARMS])) for t in TABLES)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print("Excluded", SKIPS)
    print("Initializations", STARTS)
    print("Mask seeds", layout.MASK_SEED, *(seed("mask", i) for i in range(7)))
    print("Combined mask digest", signature(principal_masks()))
    for row in design():
        print(*row)
    print("Design digest", signature(design()))
