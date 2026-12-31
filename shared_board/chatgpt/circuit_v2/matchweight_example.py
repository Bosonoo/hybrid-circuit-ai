"""A hand-checkable difference between two sets of three successes."""
from pathlib import Path
from functools import cache
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factortable_layout as io
import fourcornersr


def compare():
    # J3, block 4 (zero based), the first local witness in archived order.
    c = fourcornersr.design()
    table, seed = c.TABLES[0], c.STARTS[2]
    block = c.BLOCKS[table][4]
    graph = [e[:2] for e in c.decks(table, "left")[1]]
    fixed = (54, 32, 2, 87)
    a, b, u, v = block[:4]
    assert tuple(graph[i][0] for i in fixed[:2]) == (a, b)
    assert tuple(graph[j][1] for j in fixed[2:]) == (u, v)
    take = {graph[e][0]: e for e in fixed}
    assert len(take) == 4
    candidates = [tuple(e for e, (x, _) in enumerate(graph)
                        if x == r and (r not in take or take[r] == e))
                  for r in range(23)]
    order = sorted(range(23), key=lambda r: len(candidates[r]))

    @cache
    def count(used):
        i = used.bit_count()
        if i == 23:
            return 1
        return sum(count(used | bit) for e in candidates[order[i]]
                   if not (bit := (1 << graph[e][1])) & used)

    print("Block", block, "extension count", count(0))
    assert count(0) == 122
    full = [None] * 23
    used = 0
    for r in order:
        e = next(e for e in candidates[r] if not used & (1 << graph[e][1])
                 and count(used | (1 << graph[e][1])))
        full[r] = e
        used |= 1 << graph[e][1]
    assert used == (1 << 23) - 1 and set(fixed) <= set(full)
    print("One extension in row order", *full)
    pred = {}
    for r in io.load("fourcornersr_letters"):
        if (int(r["table"]), int(r["seed"])) != (table, seed):
            continue
        key = r["arm"], r["split"]
        if key[0] in ("left", "right") and key[1] in ("physical", "outer"):
            pred.setdefault(key, []).append(r["choices"])
    assert len(pred) == 4
    ans = {k: io.unpacked(p, 115**2) for k, p in pred.items()}
    arms = ("left", "right")
    labels = {arm: {(x, y): z for x, y, z in c.decks(table, arm)[0]} for arm in arms}
    main = control = 0
    print("Coordinates, source indices, taught, main, reversed outer")
    for h, (x, y) in enumerate(c.sites(block)):
        i, j = fixed[h // 2], fixed[2 + h % 2]
        goal = tuple(labels[u][x, y] for u in arms)
        p = tuple(ans[u, "physical"][i * 115 + j] for u in arms)
        q = tuple(ans[u, "outer"][j * 115 + i] for u in arms)
        main += (goal == p) << h
        control += (goal == q) << h
        print((x, y), (i, j), goal, p, q)
    assert (main, control) == (13, 14)


if __name__ == "__main__":
    compare()
