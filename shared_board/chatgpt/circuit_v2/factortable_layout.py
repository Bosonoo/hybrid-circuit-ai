"""FACTORTABLE. Public geometry, symbol encoding and deterministic table I/O.

No classical ML libraries are needed for this file. The reference 23-way
alphabet and decimal convention match GROVER. Code x is the tie outcome.
"""
from hashlib import sha256
from io import StringIO
import csv
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_cases as fc
import grover_cases as old

TRAIN, FIRST, END = 300, 415, 529
KINDS = ("physical", "random", "variance")
WIDTH, GAP = 128, 1.e-6
MASK_SEED = 840163
FILES = HERE/"metrics"
CHUNK = 352


def layout(cells):
    # Lexicographic in practice indices l,r. No conditioning on outcomes.
    points = {tuple(v[:2]): j for j, v in enumerate(cells)}
    assert len(points) == len(cells) == END
    out = []
    for l, (i, b, _) in enumerate(cells[:TRAIN]):
        for r, (a, j, _) in enumerate(cells[:TRAIN]):
            u = points[i, j]
            if u >= TRAIN:
                v = points[a, b]
                assert a != i and b != j and l != r
                out.append((l, r, u, v))
    trans = {(l, r): x for x, (l, r, u, v) in enumerate(out)}
    assert len(trans) == len(out)
    mirror = []
    for l, r, u, v in out:
        k = trans.get((r, l), -1)
        assert (k >= 0) == (v >= TRAIN)
        if k >= 0:
            assert (r, l, v, u) == out[k]
        mirror.append(k)
    assert {u for _, _, u, v in out} == set(range(TRAIN, END))
    return out, mirror


def mask(bits):
    assert len(bits) == WIDTH and sum(bits) == WIDTH//2
    return "".join("a" if v else "b" for v in bits)


def fixed():
    first = set(random.Random(MASK_SEED).sample(range(WIDTH), WIDTH)[:WIDTH//2])
    return {"physical": ("a"*32 + "b"*32)*2,
            "random": mask([v in first for v in range(WIDTH)])}


def code(nums):
    return old.code(nums)


def decode(s, num):
    vals = [old.SYMBOLS.index(c) for c in s if c != "."]
    assert len(vals) == num and code(vals) == s
    return vals


def packed(seq):
    # Store the complement only when not duplicated in reverse donor order.
    return [code(seq[i:i+CHUNK]) for i in range(0, len(seq), CHUNK)]


def unpacked(parts, n):
    assert len(parts) == (n+CHUNK-1)//CHUNK
    return [x for j, s in enumerate(parts) for x in decode(s, min(CHUNK, n-CHUNK*j))]


def save(label, seq, write=False, per=1500, folder=FILES):
    group = []
    wanted = set()
    def dump(batch, idx):
        name = f"factortable_{label}_{idx:03d}.csv"
        wanted.add(name)
        w = StringIO(newline="")
        table = csv.DictWriter(w, list(batch[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(batch)
        raw = w.getvalue().encode("utf8")
        assert len(raw) < 900000
        location = folder/name
        if write and not location.exists():
            with location.open("xb") as f:
                f.write(raw)
        if location.read_bytes().replace(b"\r\n", b"\n") != raw:
            raise ArithmeticError("result mismatch " + name)
    n = 0
    for item in seq:
        group.append(item)
        n += 1
        if len(group) == per:
            dump(group, len(wanted)+1)
            group = []
    if group:
        dump(group, len(wanted)+1)
    assert n and wanted == {q.name for q in folder.glob(f"factortable_{label}_???.csv")}
    print(label, n, "rows", len(wanted), "files", flush=True)


def load(label, folder=FILES):
    seq = sorted(folder.glob(f"factortable_{label}_???.csv"))
    if not seq:
        raise FileNotFoundError(label)
    for i, path in enumerate(seq, 1):
        assert path.name == f"factortable_{label}_{i:03d}.csv"
        with path.open(encoding="utf8", newline="") as f:
            yield from csv.DictReader(f)


def pin(label, folder=FILES):
    h = sha256()
    for path in sorted(folder.glob(f"factortable_{label}_???.csv")):
        h.update(path.name.encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()
