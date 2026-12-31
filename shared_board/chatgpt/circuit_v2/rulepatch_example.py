"""Two worked examples for RULEPATCH on the first table and start.

This file also runs from the top level of the offline supplement. It uses
only the released synthetic decisions. Choose no threshold or model from
these illustrative cases. The main analysis scores all cases.
"""
from collections import defaultdict
from functools import cache
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
if not (BASE / "rulepatch_cases.py").exists():
    BASE = BASE / "study"
sys.path.insert(0, str(BASE))
import factortable_layout as io
import rulepatch_cases as case


def count(rows, remaining, mask):
    """Count perfect completions of a prescribed pair of incident edges."""
    order = sorted(remaining, key=lambda i: (len(rows[i]), i))

    @cache
    def finish(used):
        n = used.bit_count()-2
        if n == len(order):
            return 1
        return sum(finish(used | bit) for bit in rows[order[n]] if not used & bit)

    assert mask.bit_count() == 2 and len(order) + 2 == len(rows)
    value = finish(mask)
    finish.cache_clear()
    return value


def find(table, start):
    raw = defaultdict(list)
    for r in io.load("rulepatch_letters"):
        if (r["split"] == "physical" and r["arm"] in ("left","right") and
                int(r["table"]) == table and int(r["seed"]) == start):
            dest = raw[int(r["step"]), r["arm"]]
            assert int(r["stripe"]) == len(dest)
            dest.append(r["choices"])
    assert len(raw) == 4
    return {k: io.unpacked(v, 115**2) for k,v in raw.items()}


def example(t, j, data):
    cells = case.full(t)
    m = [p[:2] for p in cells[300:415]]
    row, col, rule = cells[j]
    idx, left, right, _ = case.assignment(t)
    want = left[idx.index(j)], right[idx.index(j)]
    print("Target", (row,col), "rule",rule, "taught",want)
    rows = [[1 << b for a,b in m if a == x] for x in range(case.COUNT)]

    def read(s, a, b):
        return tuple(data[s,w][115*a+b] for w in ("left","right"))

    valid, wins, total, hits, clean = 0, 0, 0, 0, 0
    for a,(i,c) in enumerate(m):
        if i != row:
            continue
        for b,(r,k) in enumerate(m):
            if k != col:
                continue
            n = count(rows,set(range(case.COUNT))-{i,r},(1<<c)|(1<<k))
            if n == 0:
                print("Excluded", a, b)
                continue
            x = read(32000,a,a)
            y = read(32000,b,b)
            z = read(32000,a,b)
            assert read(8000,a,b) == want
            print(a,b,"late sources",x,y,"late output",z,"completions",n)
            valid += 1
            wins += z == want
            total += n
            hits += n*(z == want)
            clean += n*all(u != w and v != w for u,v,w in zip(x,y,want,strict=True))
    assert total == clean == 242448
    print("Early hits",total,"late hits",hits,"on",wins,"of",valid,"source pairs")
    return valid,wins,hits


def main():
    if not sys.flags.isolated or not __debug__:
        raise RuntimeError("use isolated Python with assertions")
    t, s = case.TABLES[0], case.STARTS[0]
    data = find(t,s)
    assert example(t,3,data) == (16,12,119344)
    assert example(t,49,data) == (12,12,242448)


if __name__ == "__main__":
    main()
