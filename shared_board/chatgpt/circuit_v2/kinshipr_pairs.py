"""KINSHIPR. Pair lessons inside the unmodified Islands teaching batch."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kinship_cases import make, flatten, c

LESSONS = ("partner", "order")
STRENGTH = 0.025


def matching(rows, lesson):
    """Use only existing labels. Both assignments and questions arrive in the usual order."""
    assert len(rows) == 288 and lesson in LESSONS
    by_key = defaultdict(list)
    for i, (x, y) in enumerate(rows):
        pos = x.index(y[0])
        assert pos in (0, 2) and x[0] != x[2]
        if lesson == "partner":
            key = (*x[:2-pos], -1, *x[3-pos:])
        else:
            key = (*sorted([x[:2], x[2:4]]), *x[4:])
        by_key[key].append(i)
    assert len(by_key) == 144
    perm = [-1] * len(rows)
    for a, b in by_key.values():
        x, y = rows[a]
        u, v = rows[b]
        assert y == v and x != u
        if lesson == "partner":
            assert [j for j in range(6) if x[j] != u[j]] == [2 - x.index(y[0])]
        else:
            assert a ^ b == 8 and u == x[2:4] + x[:2] + x[4:]
        perm[a], perm[b] = b, a
    assert sorted(perm) == list(range(288))
    assert all(i != j and perm[j] == i for i, j in enumerate(perm))
    return perm


def schedule(seed, lesson):
    return [matching(flatten(batch), lesson) for batch in make(seed)["islands"]]


def check():
    for i in range(1, 4):
        partner, order = (schedule(i, g) for g in LESSONS)
        assert len(partner) == len(order) == 27
        assert len(set(map(tuple, order))) == len(set(map(tuple, partner))) == 1
        assert all(a != b for row, col in zip(partner, order, strict=True)
                   for a, b in zip(row, col, strict=True))
        # Relabel one practice actor. Neither matching may accept this altered batch.
        for g in LESSONS:
            rows = flatten(make(i)["islands"][0])
            x, y = rows[0]
            rows[0] = x, (x[0]+x[2]-y[0], *y[1:])
            try:
                matching(rows, g)
            except (AssertionError, ValueError):
                continue
            raise AssertionError("bad label did not break pairing")
    print("KINSHIPR checked all 162 paired batches and six negative fixtures")


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
