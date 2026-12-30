"""CROSSGRID. Recount both diagonals of the public masked state transplants.

Usage: python -I -B crossgrid.py
Terms: practice labels are the answers actually taught. On the shuffled arm
they differ from the rule. The natural answer is a top choice with no surgery.
All co-occurrences are paired by the two donors. Each rectangle is reused.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import math
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crossgrid_sources as src
from crossgrid_sources import task, SIDES, ELECTRIC
from test_crossseat_public import decks, check_masks

N = task.N
TRAIN = 300
CELLS = list(sum((list(x) for x in task.deck()), []))
GRID = {(x, y): j for j, (x, y, _) in enumerate(CELLS)}
TRUTH = np.array([r[2] for r in CELLS])
COORD = np.array([a[:2] for a in CELLS])
SPLIT = {1: 300, 2: 415}
BOTH = ("both", "complement")
ARMS = {"both": BOTH, "historical": ("both", "flip_both"),
        "lowerA": ("first", "flip_first"), "lowerB": ("second", "flip_second"),
        "data": ("calibrated", "flip_calibrated"), "random": ("random", "flip_random")}


def rectangle():
    """Independently reconstruct a rectangle from each ordered donor pair."""
    points = []
    blocks = []
    for s in SIDES:
        for j, ((x, y), z, donor) in enumerate(decks(s)):
            u = GRID[x, y]
            assert u == SPLIT[s]+j and TRUTH[u] == z and u >= TRAIN
            blocks.append((s, j, len(donor)))
            for l, r, val, not_seen in donor:
                i, b, p = CELLS[l]
                a, q, t = CELLS[r]
                v = GRID[a, b]
                assert (i, q) == (x, y) and b != y and a != x
                assert val == TRUTH[v] and int(v >= TRAIN) == not_seen
                assert {z, val}.isdisjoint({p, t})
                points.append((l, r, u, v))
    original = {tuple(w[:2]): k for k, w in enumerate(points)}
    assert len(original) == len(points)
    check = set()
    for i, (x, b, _) in enumerate(CELLS[:TRAIN]):
        for j, (a, y, _) in enumerate(CELLS[:TRAIN]):
            if GRID[x, y] >= TRAIN:
                check.add((i, j))
    assert set(original) == check
    l, r, u, v = np.array(points).T
    both = v >= TRAIN
    trans = np.array([original.get((b, a), -1) for a, b in zip(l, r)])
    assert np.array_equal(trans >= 0, both)
    assert np.array_equal(trans[trans[both]], np.flatnonzero(both))
    assert np.array_equal(v[both], u[trans[both]])
    assert len(points) == 36319
    return (l, r, u, v), trans, blocks


def as_codes(s):
    # Alphabet is consecutive lowercase a through x. x denotes a near tie.
    alphabet = task.SYMBOLS
    assert alphabet == "".join(chr(97+j) for j in range(N+1))
    a = np.frombuffer(s.encode("ascii"), dtype=np.uint8)-97
    if not (a <= N).all():
        raise ValueError("unknown symbol")
    return a


def natural(tables, k, blocks):
    _, _, ref, practice = tables
    result = as_codes(practice[k]+"".join(ref[k, s, j] for s, j, _ in blocks))
    assert len(result) == N*N
    return result


def responses(tables, k, blocks, tag):
    obs = tables[0]
    parts = [obs[k, s, j, tag] for s, j, _ in blocks]
    assert all(size == len(z) for (_, _, size), z in zip(blocks, parts))
    return as_codes("".join(parts))


def mean_ppm(nums, freq, active=None):
    valid = freq > 0 if active is None else (freq > 0) & active
    if not valid.any():
        return -1
    a = np.array(nums)[valid]
    return round(1e6*math.fsum(float(z) for z in a/freq[valid])/len(a))


def total(x):
    return int(np.count_nonzero(x))


def tally(tickets, success):
    return np.bincount(tickets[success], minlength=N*N)


def nulls(tickets, predictions, wrong, native):
    """Chance of matching another eligible wrong corner given one of the factors.

    Use the same eligible targets for their own-response agreement comparator.
    Different numbers of donors per target do not change the weighting.
    """
    pick = tickets[wrong]
    guessed = predictions[wrong]
    f = np.bincount(pick*(N+1)+guessed, minlength=N*N*(N+1)).reshape(-1, N+1)
    n = f.sum(1)
    result = {}
    for j, label in enumerate(("row", "col")):
        scores = []
        self_hits = []
        for h in np.flatnonzero(n):
            mates = np.flatnonzero((n > 0) & (COORD[:, j] == COORD[h, j]) &
                                   (np.arange(N*N) != h))
            if not len(mates):
                continue
            # A natural tie carries no agreement credit, even if repeated.
            correct = f[h, native[mates]]*(native[mates] != N)
            scores.append(float(correct.sum())/(int(n[h])*len(mates)))
            self_hits.append(float(f[h, native[h]])/n[h] if native[h] != N else 0.)
        result[label+"_n"] = len(scores)
        for k, values in [("_null", scores), ("_own", self_hits)]:
            result[label+k] = round(1e6*math.fsum(values)/len(values)) if values else -1
    return result


def panel(t, p, natural_all, teaching, left, right):
    """Pooled counts and means over unique corner identities."""
    n = np.bincount(t, minlength=N*N)
    a, rule, label = natural_all[t], TRUTH[t], teaching[t]
    same = (p == a) & (p < N)
    correct = p == rule
    own_right = a == rule
    wrong = ~own_right
    clean = (label != left) & (label != right)
    yes = correct & own_right
    fixed, spoilt = correct & wrong, ~correct & own_right
    badsame = same & wrong
    scored = n > 0
    nat_correct = natural_all == TRUTH
    assert total(correct) == total(yes)+total(fixed)
    assert total(own_right)+total(fixed)-total(spoilt) == total(correct)
    eq = lambda b: mean_ppm(tally(t, b), n)
    out = dict(corners=total(scored), pairs=len(t), natural_right=total(scored & nat_correct),
               natural_tie=total(scored & (natural_all == N)), rule_hits=total(correct),
               taught_hits=total(p == label), natural_hits=total(same),
               wrong_pairs=total(wrong), wrong_same=total(badsame),
               same_right=total(yes), repaired=total(fixed), spoiled=total(spoilt),
               other_wrong=total(wrong & ~correct & ~same), tie=total(p == N),
               donor1=total((p == left) & (p < N)), donor2=total((p == right) & (p < N)),
               rule_ppm=eq(correct), taught_ppm=eq(p == label), same_ppm=eq(same),
               wrong_same_ppm=mean_ppm(tally(t, badsame), n, ~nat_correct),
               wrong_repair_ppm=mean_ppm(tally(t, fixed), n, ~nat_correct),
               clean_n=total(clean), clean_corners=total(tally(t, clean)),
               clean_hits=total((p == label) & clean),
               clean_ppm=mean_ppm(tally(t, (p == label) & clean), tally(t, clean)))
    return out


def coupled(u, v, a, b, ref, labels):
    return dict(n=len(u), left=total(a == TRUTH[u]), right=total(b == TRUTH[v]),
                rule_pair=total((a == TRUTH[u]) & (b == TRUTH[v])),
                target_pair=total((a == labels[u]) & (b == labels[v])),
                natural_pair=total((a == ref[u]) & (b == ref[v]) & (a != N) & (b != N)),
                one_same=total((a == ref[u]) & (a != N)),
                two_same=total((b == ref[v]) & (b != N)),
                wrong_pair=total((ref[u] != TRUTH[u]) & (ref[v] != TRUTH[v])),
                both_wrong_same=total((a == ref[u]) & (b == ref[v]) & (a != N) & (b != N)
                                      & (ref[u] != TRUTH[u]) & (ref[v] != TRUTH[v])),
                tie=total((a == N) | (b == N)))


def cell_counts(t, p, ref, labels):
    n = np.bincount(t, minlength=N*N)
    hits = tally(t, p == TRUTH[t])
    taught = tally(t, p == labels[t])
    match = tally(t, (p == ref[t]) & (p < N))
    ties = tally(t, p == N)
    return [dict(cell=int(j), n=int(n[j]), native=int(ref[j]), rule=int(TRUTH[j]),
                 target=int(labels[j]), hits=int(hits[j]), taught=int(taught[j]),
                 agreement=int(match[j]), tie=int(ties[j])) for j in np.flatnonzero(n)]


def main_case(k, tables, layout, backward=False):
    out = defaultdict(list)
    (l, r, u, v), twin, blocks = layout
    arm, seed, step = k
    ref = natural(tables, k, blocks)
    y = np.array(sum((list(z) for z in task.labels(arm)), []))
    assert np.array_equal(y[TRAIN:], TRUTH[TRAIN:])
    assert np.array_equal(responses(tables, k, blocks, "left"), ref[l])
    assert np.array_equal(responses(tables, k, blocks, "right"), ref[r])
    masks = {m: x for (id_, m), x in tables[1].items() if k == id_}
    check_masks(masks, arm)
    order = slice(None, None, -1 if backward else 1)
    ll, rr, uu, vv = l[order], r[order], u[order], v[order]
    for variant, (key, other) in ARMS.items():
        if arm not in ELECTRIC and variant not in ("data", "random"):
            continue
        common = dict(arm=arm, seed=seed, step=step, split=variant)
        a = responses(tables, k, blocks, key)
        b = responses(tables, k, blocks, other)
        both = v >= TRAIN
        if variant in ("data", "random", "both"):
            # For the full complement the mirror direction has exactly the
            # same state. When both are held it occurs in the archive twice.
            assert np.array_equal(b[both], a[twin[both]])
        if variant == "both":
            complement = masks["both"].translate(str.maketrans("ab", "ba"))
            for kind, mask in masks.items():
                if mask == complement:
                    assert np.array_equal(b, responses(tables, k, blocks, kind))
        aa, bb = a[order], b[order]
        for name, choose, t, p in (
            ("U", uu >= TRAIN, uu, aa),
            ("UtrainV", vv < TRAIN, uu, aa),
            ("UheldV", vv >= TRAIN, uu, aa),
            ("Vtrain", vv < TRAIN, vv, bb),
            ("Vheld", vv >= TRAIN, vv, bb)):
            tab = panel(t[choose], p[choose], ref, y, ref[ll[choose]], ref[rr[choose]])
            out["panel"].append(dict(**common, panel=name, **tab))
            if name == "U":
                z = nulls(t, p, ref[t] != TRUTH[t], ref)
                assert ((z["row_n"] <= tab["corners"] - tab["natural_right"]) and
                        (z["col_n"] <= tab["corners"] - tab["natural_right"]))
                out["chance"].append(dict(**common, **z))
            if variant == "both" and name in ("U", "Vtrain"):
                out["cells"].extend(dict(**common, panel=name, **v_) for v_ in
                                    cell_counts(t[choose], p[choose], ref, y))
        for name, idx in (("one", vv < TRAIN), ("two", (vv >= TRAIN) & (uu < vv)),
                          ("two_distinct", (vv >= TRAIN) & (uu < vv) & (TRUTH[uu] != TRUTH[vv]))):
            z = coupled(uu[idx], vv[idx], aa[idx], bb[idx], ref, y)
            out["rectangles"].append(dict(**common, panel=name, **z))
    return out


def checks(t):
    def ident(row):
        return row["arm"], row["seed"], row["step"], row["split"], row["panel"]
    w = {ident(r): r for r in t["panel"]}
    pairs = {ident(r): r for r in t["rectangles"]}
    assert len(w) == len(t["panel"]) and len(pairs) == len(t["rectangles"])
    for a in ELECTRIC:
        for i in (1, 2, 3):
            def tab(split, panel):
                return w[a, i, 32000, split, panel]
            seen, held, rnd = tab("both", "Vtrain"), tab("both", "U"), tab("random", "U")
            dual = pairs[a, i, 32000, "both", "two"]
            entries = [v for v in t["cells"] if (v["arm"], v["seed"], v["step"]) == (a, i, 32000)]
            sel = lambda kind: [v for v in entries if v["panel"] == kind]
            assert all(sum(e["n"] for e in sel(p)) == tab("both", p)["pairs"] for p in ("Vtrain","U"))
            # PPM values are rounded for storage. No decision may be ambiguous at a boundary.
            at = lambda u, v: abs(u - v) <= 1
            for x, threshold in ((seen["taught_ppm"], 800000), (held["rule_ppm"], 200000),
                                 (held["wrong_same_ppm"], 600000),
                                 (held["wrong_same_ppm"]-rnd["wrong_same_ppm"], 200000)):
                assert not at(x, threshold)
            neg = (seen["taught_ppm"] >= 800000 and held["rule_ppm"] < 200000)
            enough = held["wrong_same_ppm"] >= 600000 and rnd["wrong_same_ppm"] >= 0
            error = enough and held["wrong_same_ppm"]-rnd["wrong_same_ppm"] >= 200000
            t["checks"].append(dict(arm=a, seed=i, practiced_ppm=seen["taught_ppm"],
                held_ppm=held["rule_ppm"], wrong=held["corners"]-held["natural_right"],
                same_error_ppm=held["wrong_same_ppm"], random_error_ppm=rnd["wrong_same_ppm"],
                first=int(neg), second=int(error), joint_negative=int(neg and error),
                rectangles=dual["n"], hit=dual["rule_pair"],
                positive=int(10*dual["rule_pair"] > 9*dual["n"])))


def grade(verify_both=True):
    src.anchored()
    tables = src.read_tables(True)
    layout = rectangle()
    out = defaultdict(list)
    for key in sorted(tables[3]):
        data = main_case(key, tables, layout)
        if verify_both:
            assert data == main_case(key, tables, layout, True)
        for t in data:
            out[t].extend(data[t])
    checks(out)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    options = p.parse_args()
    data = grade()
    for key, values in data.items():
        src.export(key, values, options.write, part=3200 if key == "cells" else 1000)
    for row in data["checks"]:
        print(*row.values())
