"""SEVENWIRE. Check the complete finite witness. No matching code imported."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Enable assertions")


def verify(rows, reverse=False):
    values = defaultdict(dict)
    counts = (1, 3, 5, 9, 16)
    high = {0:4, 1:5, 3:5, 5:6}
    for block, active, source, tail, point in rows:
        assert 1 <= block <= 5 and 0 <= active <= block
        assert 0 <= point < 7**block
        bank = values[block, active]
        assert (source, tail) not in bank
        bank[source, tail] = tuple((point // (7**i)) % 7 for i in range(block))

    out = []
    for size in (range(5, 0, -1) if reverse else range(1, 6)):
        count = counts[size-1]
        special = (2**size) * count
        n = special + int(size >= 3)
        for step in (range(size, -1, -1) if reverse else range(size+1)):
            issued = values[size, step]
            expected = n*2**step
            assert len(issued) == len(set(issued.values())) == expected
            restrictions = middle = hi = 0
            for code, later in product(range(n), range(2**step)):
                word = issued[code, later]
                y = 0 if code == special else code // count
                for i, digit in enumerate(word):
                    initial = (y >> (size-i-1)) % 2
                    if i >= step:
                        assert 3*initial <= digit <= 3*initial + 2
                        if i == step:
                            assert digit in high
                        continue
                    on = (later >> i) % 2
                    if not on:
                        # The two possible sets on the low side.
                        assert initial <= digit <= initial+2
                        continue
                    prefix = later % (2**i)
                    announced = values[size, i][code, prefix][i]
                    # A contact carrying a high-side label can only use
                    # the advertised high digit or the center later on.
                    assert digit == 3 or digit == high[announced]
                    restrictions += 1
                    middle += int(digit == 3)
                    hi += int(digit > 3)
            out.append(dict(size=size, stage=step, sources=n, pairs=expected,
                            checks=restrictions, center=middle, high=hi))
    assert len(values) == 20
    return out[::-1] if reverse else out


def witness(reverse=False):
    path = ROOT/"metrics"/"pairwire_seven_maps_001.csv"
    with path.open("r", encoding="ascii", newline="") as f:
        data = csv.reader(f)
        assert next(data) == ["block", "active", "source", "tail", "point"]
        rows = [tuple(map(int, r)) for r in data]
    return verify(rows[::-1] if reverse else rows, reverse)


def catalog(end=100):
    # Alternative enumeration of all products without a recurrence.
    out = []
    for m in range(1, end + 1):
        best = (0, False)
        for e in range(m//5+1):
            for d in range((m-5*e)//4+1):
                for c in range((m-5*e-4*d)//3+1):
                    b = (m-5*e-4*d-3*c)//2
                    best = max(best, (16**e * 9**d * 5**c * 3**b, bool(e+d+c)))
        for k in range(2*m, 3*m):
            if 6**m <= 2**k < 7**m:
                needed = 2**(k-2*m)
                valid = best[0] > needed or (best[0] == needed and best[1])
                out.append(dict(m=m, k=k, needed=needed, capacity=best[0],
                                spare=int(best[1]), covered=int(valid)))
    return out


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["--reverse"])
    rows = witness(len(sys.argv) > 1)
    print("Complete maps", len(rows), "entries", sum(r["pairs"] for r in rows),
          "compatibility checks", sum(r["checks"] for r in rows))
    sizes = catalog()
    assert all(r["covered"] for r in sizes if r["m"] <= 30)
    print("Through 30", sum(r["m"] <= 30 for r in sizes),
          "through 100", sum(r["covered"] for r in sizes), "of", len(sizes))
    print("First uncovered", next(r for r in sizes if not r["covered"]))
