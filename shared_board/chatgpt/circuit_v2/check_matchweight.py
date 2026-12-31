"""Enumerate every matching directly and recount MATCHWEIGHT on ordinary sets.

This second calculation uses the original random draws, label generator and
CSV reader. It avoids the permanent, integer score conversion, decoding,
bit-set, histogram and comparison routines of matchweight.py. It checks the
288 aggregate rows plus the supplied local witnesses. An extra recount gives
each distinct tuple of four reminders weight one, ignoring repeated completions.
"""
import argparse
from collections import Counter, defaultdict
from functools import cache
from itertools import product, combinations
import math
from pathlib import Path
import struct
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factortable_layout as io
import fourcornersr as design

GAP = 1e-6
K = (1, 2, 3, 4)
RULE = {"paired": (1, 1), "away": (2, 2), "dominated": (3, 3), "hard": (4, 2)}


def direct(n, graph, rects):
    """Enumerate a bijection once in order of increasing column degree."""
    adj = [[(r, i, 1 << r) for i, (r, c) in enumerate(graph) if c == j]
           for j in range(n)]
    order = sorted(range(n), key=lambda j: (len(adj[j]), -j))

    @cache
    def alive(depth, used):
        if depth == n:
            return True
        return any(not used & bit and alive(depth + 1, used | bit)
                   for r, i, bit in adj[order[depth]])

    rows, cols = [-1] * n, [-1] * n
    counts = [Counter() for _ in rects]
    sample = [{} for _ in rects]
    groups = [(rc[0], rc[1], rc[2], rc[3], count, one)
              for rc, count, one in zip(rects, counts, sample, strict=True)]

    def next_col(depth, used):
        if depth == n:
            for r, s, x, y, tally, one in groups:
                key = (rows[r], rows[s], cols[x], cols[y])
                tally[key] += 1
                if key not in one:
                    one[key] = tuple(rows)
            return
        c = order[depth]
        for r, i, bit in adj[c]:
            if not used & bit and alive(depth + 1, used | bit):
                rows[r] = cols[c] = i
                next_col(depth + 1, used | bit)

    try:
        next_col(0, 0)
        return counts, sample
    finally:
        alive.cache_clear()


def inputs(prefix, group):
    pred = defaultdict(dict)
    for r in io.load(prefix + "letters"):
        job = int(r["table"]), int(r["seed"]), r["arm"], r["split"]
        pred[job][int(r["stripe"])] = r["choices"].replace(".", "")
    assert len(pred) == 36 * 11
    output = {}
    for tag, d in pred.items():
        row = "".join(d[i] for i in range(len(d)))
        assert len(row) == 115**2 and set(row) <= set("abcdefghijklmnopqrstuvwx")
        output[tag] = row
    vec = {}
    for r in io.load(group + "logits"):
        key = int(r["table"]), int(r["seed"]), r["arm"], int(r["index"])
        arr = [struct.unpack(">f", int(r["p" + str(z)]).to_bytes(4, "big"))[0]
               for z in range(23)]
        assert all(map(math.isfinite, arr))
        vec[key] = arr
    assert len(vec) == 36 * 115
    return output, vec


def levels(pred, scores, names, t, s, edges, aims):
    """Use coordinate comparisons on binary32 values widened exactly to doubles."""
    result = {}
    for i, (r, _) in enumerate(edges):
        for j, (_, c) in enumerate(edges):
            if (r, c) not in aims:
                continue
            choices = {}
            output = {}
            for d, cut, swap in names:
                if d not in choices:
                    args, level = [], 4
                    for arm, y in zip(("left", "right"), aims[r, c], strict=True):
                        a = arm if d == 1 else arm + "0"
                        job = t, s, a
                        args.append((job, chr(97 + y)))
                        u, v = scores[job + (i,)], scores[job + (j,)]
                        if u[y] == max(u) or v[y] == max(v):
                            level = 1
                        elif level > 2:
                            refute = [h for h in range(23) if h != y and u[h] >= u[y] and v[h] >= v[y]]
                            if not refute:
                                level = 2
                            elif not any(u[h] - u[y] > GAP and v[h] - v[y] > GAP for h in refute):
                                level = 3
                    choices[d] = (args, level)
                args, level = choices[d]
                ij = j * 115 + i if swap else i * 115 + j
                ok = all(pred[job + (cut,)][ij] == token for job, token in args)
                output[d, cut, swap] = level if ok else 0
            result[i, j] = output
    return result


@cache
def subsets(wins, k):
    return set(combinations(wins, k))


@cache
def differences(primary, alternatives, k):
    a = subsets(primary, k)
    b = set().union(*(subsets(s, k) for s in alternatives))
    return tuple(map(int, (bool(a), bool(b), bool(a-b), bool(b-a),
                           bool(a-b and b-a), len(a-b), len(b-a))))


def number(code):
    return sum(2**i for i in code)


def check_case(ex, idx, b, key, variants, w, main, controls):
    if (b, key) not in idx:
        return
    for r in idx[b, key]:
        if r["rule"] != ex:
            continue
        assert w == int(r["extensions"]) and number(main) == int(r["main_mask"])
        z = tuple(i for i in range(4) if 2**i & int(r["subset"]))
        assert len(z) == int(r["k"])
        if r["side"] == "gain":
            assert set(z) <= set(main) and not any(set(z) <= set(h) for h in controls)
            assert r["split"] == "none"
        else:
            i = variants.index((int(r["decay"]), r["split"]))
            assert not set(z) <= set(main) and set(z) <= set(controls[i])
            assert number(controls[i]) == int(r["other_mask"])
        assert "checked" not in r
        r["checked"] = True

def audit(c, pred, vec, t, s, edges, rects, counts, examples, panel, fields, checks):
    names = list(product((0, 1), sorted(c.principal_masks()), (False, True)))
    names.remove((1, "physical", False))
    names.insert(0, (1, "physical", False))
    controls = [(d, tag + ("_reverse" if flag else "")) for d, tag, flag in names[1:]]
    ver = [c.decks(t, arm)[0] for arm in ("left", "right")]
    aims = {(r, q): (y, z) for (r, q, y), (u, v, z) in zip(*ver, strict=True)
            if y != z and (r, q) == (u, v)}
    assert len(aims) == 24
    ans = levels(pred, vec, names, t, s, edges, aims)
    stats = defaultdict(Counter)
    unit = defaultdict(Counter)
    raw_overlap = []
    idx = defaultdict(list)
    for a in examples:
        if a["panel"] == panel:
            idx[int(a["block"]), tuple(int(a[k]) for k in ("first_row", "second_row",
                                                          "first_col", "second_col"))].append(a)
    for b, block in enumerate(rects):
        for key, w in sorted(counts[b].items()):
            er, es, ec, ed = key
            matrix = [ans[i, j] for i in (er, es) for j in (ec, ed)]
            by_gate = {}
            for level in K:
                by_gate[level] = [tuple(h for h in range(4) if matrix[h][q] >= level)
                                  for q in names]
            for name, (a, v) in RULE.items():
                main = by_gate[a][0]
                others = by_gate[v][1:]
                opts = frozenset(others)
                if name == "paired" and max(map(len, opts)) == 4:
                    assert len(main) == 4
                    for (d0, tag), alt in zip(controls, others, strict=True):
                        if len(alt) == 4:
                            raw_overlap.append(dict(panel=panel, block=b, first_row=er,
                                second_row=es, first_col=ec, second_col=ed, extensions=w,
                                decay=d0, split=tag))
                check_case(name, idx, b, key, controls, w, main, others)
                for k in K:
                    for f, flag in zip(fields, differences(main, opts, k), strict=True):
                        if flag:
                            stats[name, k][f] += w * flag
                            unit[name, k][f] += flag
    records = []
    for (name, k), v in sorted(stats.items()):
        row = checks[panel, name, k]
        assert int(row["occurrences"]) == sum(sum(h.values()) for h in counts)
        assert all(int(row[f]) == v[f] for f in fields), (panel, name, k, row, v)
        counts0 = unit[name, k]
        records.append(dict(panel=panel, rule=name, k=k, tuples=sum(map(len, counts)),
                            **{f: counts0[f] for f in fields}))
    assert len(records) == 16
    return records, raw_overlap


def main():
    begin = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--elapsed", type=float, default=0)
    a = cli.parse_args()
    if not 0 <= a.elapsed < 7200:
        cli.error("elapsed time")
    if a.write:
        import shutil
        if shutil.disk_usage(Path(__file__).parent).free < 17 * 2**30:
            raise OSError("local space")

    def elapsed():
        cost = time.monotonic() - begin + a.elapsed
        if cost >= 7200:
            raise TimeoutError("MATCHWEIGHT time limit")
        return round(cost, 3)

    examples = list(io.load("matchweight_examples"))
    fields = ("main", "other", "main_only", "other_only", "both", "gain_subsets", "lost_subsets")
    checks = {(r["panel"], r["rule"], int(r["k"])): r for r in io.load("matchweight_summary")}
    assert len(checks) == 288
    allrows, overlap = [], []
    for c, group, prefix, letters in [(design.old, "scorepool_first_", "fourcorners_", "GHI"),
                                       (design.design(), "scorepool_fresh_", design.PREFIX, "JKL")]:
        pred, vec = inputs(prefix, group)
        for t, letter in zip(c.TABLES, letters, strict=True):
            edges = [(i, j) for i, j, _ in c.decks(t, "right")[1]]
            rects = c.BLOCKS[t]
            counts, sample = direct(23, edges, rects)
            print(letter, sum(counts[0].values()), "matchings", elapsed(), flush=True)
            for j, s in enumerate(c.STARTS):
                records, shared = audit(c, pred, vec, t, s, edges, rects, counts, examples,
                                        letter + str(j+1), fields, checks)
                allrows.extend(records)
                for r in shared:
                    key = tuple(r[f] for f in ("first_row", "second_row", "first_col", "second_col"))
                    full = sample[r["block"]][key]
                    assert {edges[i][1] for i in full} == set(range(23))
                    assert tuple(edges[i][0] for i in full) == tuple(range(23))
                    overlap.append(dict(**r, matching=".".join(str(i) for i in full)))
            print(letter, "checked", elapsed(), flush=True)
    assert all(e.get("checked") for e in examples)
    assert len(allrows) == len(checks)
    io.save("matchweight_local", allrows, a.write)
    io.save("matchweight_overlap", overlap, a.write)
    print("Direct pass", len(checks), "summaries", len(examples), "examples", elapsed())


if __name__ == "__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("Use python -I -B -S with assertions enabled")
    main()
