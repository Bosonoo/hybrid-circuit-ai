"""Independent FREEDONOR checks. No optimizer, neural software or NumPy.

1. Replay all feasible witnesses, both panels, directly from letter strings.
2. Recompute by plain Python the two dissociation extrema in all nine main
   fits using a different recursion with monotone dominance and star bounds.
3. Also report exploratory limits if donors can vary by target cell.
"""
import argparse
from collections import defaultdict
import itertools
import math
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_cases as fc
import factortable_layout as gl

FIELDS = ("table","seed","arm","step","split")


def key(item):
    return tuple(item[k] for k in FIELDS)


def unpack(x):
    return [ord(t)-ord("a") for t in x if t != "."]


def grids():
    assert gl.pin("trans_letters") == "ae0ff6b2c0b2fc2c2dcf0ac3e6a7e1f013f42ae4f3ef5abc682a1f31bfdba6a0"
    data = defaultdict(list)
    for r in gl.load("trans_letters"):
        s = data[key(r)]
        assert len(s) == int(r["stripe"])
        s.append(r["choices"])
    assert len(data) == 144
    for h in sorted(data):
        arr = unpack("".join(data[h]))
        assert len(arr) == 115**2 and min(arr) >= 0 and max(arr) <= 23
        yield h, [arr[k:k+115] for k in range(0, len(arr), 115)]


def inputs(h):
    p, m, r = fc.decks(int(h[0]), h[2], final=True)
    order = {v[:2]: i for i, v in enumerate(m)}
    x = [[order[i, j] for j in range(23) if (i, j) in order] for i in range(23)]
    y = [[order[i, j] for i in range(23) if (i, j) in order] for j in range(23)]
    return p, r, order, x, y


def local(x, y, matrix, target):
    all_won = any_won = 0
    for i, j, z in target:
        flags = [matrix[u][v] == z for u in x[i] for v in y[j]]
        all_won += all(flags)
        any_won += any(flags)
    return all_won, any_won


def direct(row, order, matrix, p, r):
    a = unpack(row["rows"])
    b = unpack(row["cols"])
    assert len(a) == len(b) == 23
    active = {(i,t) for i,t in enumerate(a)} | {(u,j) for j,u in enumerate(b)}
    assert len(active) == int(row["prefixes"])
    for target, lab in ((p,"p"), (r,"r")):
        correct = sum(matrix[order[i, a[i]]][order[b[j], j]] == z for i,j,z in target)
        assert correct == int(row["w_"+lab])
        if row["panel"] == lab:
            assert correct == int(row["high" if row["side"] == "min" else "low"])
    assert int(row["high"])-int(row["low"]) == int(row["gap"]) >= 0


def eliminate(left, right, costs):
    """Drop one safely replaceable value at a time. Try high IDs first."""
    left = [sorted(v) for v in left]
    right = [sorted(v) for v in right]

    def sweep(xs, ys, get):
        changed = False
        for group in xs:
            for u in group[:]:
                for v in reversed(group):
                    if v == u:
                        continue
                    # Maximum total cost increase for v in place of u.
                    above = sum(max(get[v][q] - get[u][q] for q in d) for d in ys)
                    if above <= 0:
                        group.remove(u)
                        changed = True
                        break
        return changed

    tr = list(zip(*costs))
    while True:
        a = sweep(right, left, tr)
        b = sweep(left, right, costs)
        if not a and not b:
            return left, right


def independent(x, y, replies, target, misses=False):
    """Minimize successes or misses. No DP tables or dual messages."""
    weights = [[0]*115 for i in range(115)]
    for i, j, z in target:
        for u in x[i]:
            for v in y[j]:
                weights[u][v] = int((replies[u][v] == z) != misses)
    left, right = eliminate(x, y, weights)
    if math.prod(map(len, left)) > math.prod(map(len, right)):
        left, right = right, left
        weights = list(zip(*weights))
    # For each right choice v allow every unassigned left variable to
    # minimize against v separately. This gives a lower bound. Assigning a
    # common left choice adds a nonnegative penalty for each v.
    vertices = sorted(v for group in right for v in group)
    total = {v:0 for v in vertices}
    moves = []
    for xs in left:
        least = {v:min(weights[u][v] for u in xs) for v in vertices}
        for v in vertices:
            total[v] += least[v]
        if len(xs)>1:
            moves.append([[v for v in vertices if weights[u][v] > least[v]] for u in xs])
    moves.sort(key=lambda t: (-min(map(len,t)), len(t)))
    best = len(target)+1
    calls = 0

    def visit(i):
        nonlocal best, calls
        calls += 1
        lower = sum(min(total[v] for v in group) for group in right)
        if lower >= best:
            return
        if i == len(moves):
            best = lower
            return
        for penalized in moves[i]:
            for v in penalized:
                total[v] += 1
            visit(i+1)
            for v in penalized:
                total[v] -= 1
            if best == lower:
                return

    visit(0)
    return (len(target)-best if misses else best), calls


def run(save):
    t0 = time.monotonic()
    reports = {key(z): z for z in gl.load("free_scores")}
    witnesses = defaultdict(list)
    for z in gl.load("free_extrema"):
        witnesses[key(z)].append(z)
    assert len(reports) == len(witnesses) == 144
    deck = []
    verified = 0
    for h, matrix in grids():
        p, r, order, x, y = inputs(h)
        t = reports[h]
        assert math.prod(map(len,x+y)) == int(t["assignments"])
        cells = witnesses[h]
        wanted = set(itertools.product(("p","r"),("min","max")))
        assert len(cells) == 4 and {(row["panel"],row["side"]) for row in cells} == wanted
        for row in cells:
            direct(row, order, matrix, p, r)
            for k in ("low", "high"):
                assert t[row["panel"]+"_"+row["side"]+"_"+k[:2]] == row[k]
            verified += 1
        out = dict(zip(FIELDS,h))
        for lab, target in (("p",p), ("r",r)):
            lo, hi = local(x, y, matrix, target)
            out[lab+"_all"], out[lab+"_any"] = lo,hi
            assert lo <= int(t[lab+"_min_hi"]) <= int(t[lab+"_max_lo"]) <= hi
        out.update(p_min=-1, r_max=-1, p_calls=0, r_calls=0)
        if h[2:] == ("permute","8000","physical"):
            a, u = independent(x, y, matrix, p)
            b, v = independent(x, y, matrix, r, True)
            assert a == int(t["p_min_lo"]) == int(t["p_min_hi"])
            assert b == int(t["r_max_lo"]) == int(t["r_max_hi"])
            out.update(p_min=a, r_max=b, p_calls=u, r_calls=v)
            print(out, flush=True)
        deck.append(out)
        assert time.monotonic()-t0 < 300 and shutil.disk_usage(HERE).free > 17*2**30
    assert verified == 576 and sum(q["p_calls"]>0 for q in deck)==9
    gl.save("free_cells", deck, save)
    print("Witnesses", verified, "seconds", round(time.monotonic()-t0, 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
