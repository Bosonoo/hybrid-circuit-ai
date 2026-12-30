"""CLEARGRID. Solver control on the six noisy RULEPATCH panels.

Only the scorer inspects truths. Compute both axes from their own corrupted
observation list. The two answers must agree on all 529 cells, not just the
ones the model sees. This does not inspect any training files.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cleargrid import solve
import factortable_layout as out
import rulepatch_cases as c

N = c.COUNT


def evaluate(table, version, axis, rev):
    practice = c.decks(table, version)[0]
    data = [(x, y, v) if axis == 0 else (y, x, v) for x, y, v in practice]
    if rev:
        data.reverse()
    solution, edits, heights = solve(N, data, rev)
    columns = [row[:2] for row in data]
    degree = Counter(i for i, j in columns)
    reps = Counter((i, v) for i, j, v in data)
    flagged = {i for i, v in reps if reps[i, v]>1}
    assert heights[-1] == N*len(flagged) and 2 <= len(heights) <= 3
    if axis:
        found = tuple(zip(*solution, strict=True))
        edits = tuple(sorted((b, a) for a, b in edits))
    else:
        found = solution
    rule = c.full(table)
    correct = [(found[x][y] == z) for x, y, z in rule]
    assert len(correct) == 529 and all(correct)
    assert set(edits) == {tuple(rule[t][:2]) for t in c.assignment(table)[0]}
    assert len(edits) == 23
    return dict(table=table, version=version, axis=("rows","columns")[axis],
                min_given=min(degree.values()), max_given=max(degree.values()),
                flags=len(flagged), certified=heights[0], first=heights[1],
                additional=heights[-1]-heights[1], passes=len(heights)-1,
                complete_lines=heights[-1]//N, period=N, errors=len(edits),
                practice=sum(correct[:300]), monitor=sum(correct[300:415]),
                other=sum(correct[415:]), tabhash=c.signature(found),
                edithash=c.signature(edits))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--reverse", action="store_true")
    a.add_argument("--write", action="store_true")
    args=a.parse_args()
    assert not (args.reverse and args.write)
    trials=[(t,v,axis) for t in c.TABLES for v in ("left","right") for axis in (0,1)]
    rows=[evaluate(*job, args.reverse) for job in (trials[::-1] if args.reverse else trials)]
    if args.reverse:
        rows.reverse()
    for k in range(0,len(rows),4):
        for name in ("tabhash","edithash"):
            assert len({r[name] for r in rows[k:k+4]}) == 1
    out.save("cleargrid",rows,args.write)
    print("Cases",len(rows),"min and max certified",
          min(v["certified"] for v in rows),max(v["certified"] for v in rows))


if __name__ == "__main__":
    main()
