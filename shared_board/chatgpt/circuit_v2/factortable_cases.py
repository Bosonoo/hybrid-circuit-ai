"""Fixed conditions for the FACTORTABLE confirmation. Pure Python, no weights."""
from hashlib import sha256
import json
from pathlib import Path
import random

TABLES = (193051, 507667, 820993)
STARTS = (72011, 82013, 92033)
ARMS = ("rule", "permute", "rule0", "permute0")
SAVES = (0, 100, 2000, 4000, 6000, 8000, 12000, 16000, 20000, 24000, 28000, 32000)
MILESTONES = (100, 8000, 32000)
PREFIX = "v2factortable30"
COUNT = 23


def full(which):
    if which not in TABLES:
        raise ValueError("not a registered table")
    generator = random.Random(which)
    places = generator.sample(range(COUNT), COUNT)
    offsets = generator.sample(range(COUNT), COUNT)
    cells = [(p, j, places[(i+k) % COUNT]) for i, p in enumerate(places)
             for j, k in enumerate(offsets)]
    generator.shuffle(cells)
    assert len({c[:2] for c in cells}) == len(cells) == COUNT**2
    return cells


def decks(which, arm, final=False):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    cells = full(which)
    panels = [cells[:300], cells[300:415]]
    if arm.startswith("permute"):
        y = [c[2] for c in panels[0]]
        z = random.Random(which+32).sample(y, len(y))
        assert sorted(z) == sorted(y)
        panels[0] = [(a, b, q) for (a, b, _), q in zip(panels[0], z)]
    if final:
        panels.append(cells[415:])
    return panels


def order():
    jobs = []
    # One of the four arms from each table/start pair per round, rotating
    # arm order deterministically. No choice based on an observed score.
    for lap in range(len(ARMS)):
        for j, seed in enumerate(STARTS):
            for k, table in enumerate(TABLES):
                jobs.append((table, seed, ARMS[(lap+j+k) % 4]))
    assert len(set(jobs)) == len(jobs) == 36
    return jobs


def name(table, seed, arm):
    if table not in TABLES or seed not in STARTS or arm not in ARMS:
        raise ValueError("unknown job")
    return f"{table}_{seed}_{arm}"


def signature(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode("utf8")).hexdigest()


def filehash(path):
    return sha256(Path(path).read_bytes()).hexdigest()
