"""Score FACTORTABLE from the public symbolic predictions (NumPy, no PyTorch).

Default is to check all grade files exactly. Every training geometry is
regenerated, duplicate complements are verified by the full-array digests,
and the primary gates are calculated on exact fractions.
"""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import median
import argparse
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_cases as fc
import factortable_layout as grid
import grover_cases as old

M = grid.TRAIN
N = fc.COUNT
END = grid.END
PANELS = {"all": (M, END), "monitor": (M, grid.FIRST), "sealed": (grid.FIRST, END)}


def key(row):
    return int(row["table"]), int(row["seed"]), row["arm"]


def identifier(rows):
    return key(rows) + (int(rows["step"]), rows["split"])


def trajectories():
    tracks = defaultdict(list)
    tickets = defaultdict(dict)
    init = {}
    for v in grid.load("tickets"):
        job = key(v)
        step = int(v["step"])
        assert step not in tickets[job]
        assert (len(v["resume"]) == 64) == (step == 2000)
        tickets[job][step] = v["model"]
        if step == 0:
            assert v["model"] == init.setdefault(job[1], v["model"])
    assert len(set(init.values())) == 3
    for v in grid.load("series"):
        row = {k: int(v[k]) for k in ("step", "practice", "monitor", "floor")}
        row["peak"] = float(v["peak"])
        assert 0 <= row["practice"] <= M and 0 <= row["monitor"] <= 115
        assert row["peak"] >= 0 and np.isfinite(row["peak"])
        tracks[key(v)].append(row)
    assert set(tracks) == set(tickets) == set(fc.order())
    for job in fc.order():
        assert tuple(tickets[job]) == fc.SAVES
        assert [v["step"] for v in tracks[job]] == list(range(0, 32001, 25))
    return tracks, tickets


@lru_cache(maxsize=3)
def boards(table):
    cells = fc.full(table)
    edges, mirror = grid.layout(cells)
    l, r, u, v = np.array(edges).T
    truth = np.asarray([a[2] for a in cells])
    places = np.asarray([a[:2] for a in cells])
    assert np.all((truth[u] != truth[l]) & (truth[u] != truth[r]))
    assert np.all((truth[v] != truth[l]) & (truth[v] != truth[r]))
    return (l, r, u, v), np.array(mirror), truth, places, fc.signature(edges)


def witnesses(tickets):
    # Keep one split's coded answers in memory at a time.
    rows = iter(grid.load("symbols"))
    meta = iter(grid.load("runs"))
    for job in fc.order():
        (l, r, u, v), mirror, truth, xy, stamp = boards(job[0])
        labels = np.array([z for d in fc.decks(job[0], job[2], True) for _, _, z in d])
        assert np.array_equal(labels[M:], truth[M:])
        for step in fc.MILESTONES:
            common = None
            for name in grid.KINDS:
                uid = (*job, step, name)
                doc = next(meta)
                assert identifier(doc) == uid
                assert doc["geometry"] == stamp and doc["model"] == tickets[job][step]
                assert doc["mask"] == grid.fixed().get(name, doc["mask"])
                assert grid.mask([k == "a" for k in doc["mask"]]) == doc["mask"]
                nc = tuple(doc[k] for k in (
                    "practice", "monitor", "reserved", "hidden", "reserved_trace"))
                if common is None:
                    common = nc
                assert common == nc
                native = np.array(sum((grid.decode(s, n)
                                      for s, n in zip(nc[:3], (M, 115, 114))), []))
                preds = []
                for kind, n in (("forward", len(l)), ("inverse", int((v < M).sum()))):
                    seq = []
                    for j in range((n+grid.CHUNK-1)//grid.CHUNK):
                        part = next(rows)
                        assert identifier(part) == uid and part["direction"] == kind
                        assert int(part["index"]) == j
                        seq.append(part["choices"])
                    preds.append(np.array(grid.unpacked(seq, n)))
                a, missing = preds
                b = np.empty_like(a)
                b[v < M] = missing
                b[v >= M] = a[mirror[v >= M]]
                assert fc.signature([a.tolist(), b.tolist()]) == doc["digest"]
                yield uid, (l, r, u, v), truth, xy, native, labels, a, b
    assert next(rows, None) is None and next(meta, None) is None


def freq(tags, take=None):
    return np.bincount(tags if take is None else tags[take], minlength=END)


def total(x):
    return int(np.count_nonzero(x))


def macro(nums, freq):
    ii = np.flatnonzero(freq)
    if len(ii) == 0:
        return None
    return sum(Fraction(int(nums[j]), int(freq[j])) for j in ii)/len(ii)


def ppm(f):
    return -1 if f is None else round(1000000*f)


def margins(target, p, l, r, truth, ref, labels):
    # "label" is the actual target in study (shuffled for trained cells).
    rule = truth[target]
    gold = labels[target]
    count = freq(target)
    actual = ref[target]
    ok = (p == rule)
    orig = (actual == rule)
    same = (p == actual) & (p != N)
    right = p == gold
    clean = (ref[l] != gold) & (ref[r] != gold)
    extra = (clean & (ref[l] < N) & (ref[r] < N) & (gold != rule)
             & (labels[l] != gold) & (labels[r] != gold))
    eligible = freq(target, clean)
    divergent = freq(target, extra)
    wrong = freq(target, ~orig)
    values = dict(rule=macro(freq(target, ok), count),
                  taught=macro(freq(target, right), count),
                  self=macro(freq(target, same), count),
                  clean=macro(freq(target, right & clean), eligible),
                  exceptions=macro(freq(target, right & extra), divergent),
                  repeat=macro(freq(target, same & ~orig), wrong),
                  repair=macro(freq(target, ok & ~orig), wrong))
    row = dict(targets=total(count), pairs=len(p), orig=total(orig), hit=total(ok),
               labelled=total(right), repaired=total(ok & ~orig), spoiled=total(~ok & orig),
               ties=total(p == N), left=total((p == ref[l]) & (p < N)),
               right=total((p == ref[r]) & (p < N)), retained=total(eligible),
               available=total(clean), clean_hit=total(right & clean), wrong=total(wrong),
               repeated=total(~orig & same), errors=total(~orig),
               exception_targets=total(divergent), exception_n=total(extra),
               exception_hit=total(extra & right),
               **{k+"_ppm": ppm(v) for k, v in values.items()})
    assert row["orig"]+row["repaired"]-row["spoiled"] == row["hit"]
    return row, values


def relations(u, v, a, b, truth, ref, labels):
    x, y = a == truth[u], b == truth[v]
    return dict(n=len(u), u=total(x), v=total(y), dual=total(x & y),
                different=total(truth[u] != truth[v]),
                dual_different=total(x & y & (truth[u] != truth[v])),
                natural=total((a == ref[u]) & (b == ref[v]) & (a < N) & (b < N)),
                labelled=total((a == labels[u]) & (b == labels[v])),
                old_dual=total((truth[u] == ref[u]) & (truth[v] == ref[v])),
                ties=total((a == N) | (b == N)))


def contrast(t, p, truth, ref, xy):
    # Corner-matched wrong-answer specificity, wrong natural decisions only.
    wrong = truth[t] != ref[t]
    f = np.bincount((N+1)*t[wrong]+p[wrong], minlength=END*(N+1)).reshape(END, N+1)
    n = f.sum(1)
    out = {}
    for j, side in enumerate(("row", "column")):
        observed, null = [], []
        for h in np.flatnonzero(n):
            m = np.flatnonzero((n > 0) & (xy[:, j] == xy[h, j]) & (np.arange(END) != h))
            if len(m) == 0:
                continue
            x = int((f[h, ref[m]]*(ref[m] != N)).sum())
            null.append(Fraction(x, int(n[h])*len(m)))
            observed.append(Fraction(int(f[h, ref[h]]) if ref[h] != N else 0, int(n[h])))
        out[side+"_size"] = len(null)
        for k, seq in (("self", observed), ("null", null)):
            out[side+"_"+k] = ppm(sum(seq)/len(seq) if seq else None)
    return out


def grade():
    tracks, receipts = trajectories()
    stats = defaultdict(list)
    store = {}
    geometry = {}
    practice = {}
    for uid, edges, truth, xy, ref, labels, a, b in witnesses(receipts):
        table, seed, arm, step, kind = uid
        job = (table, seed, arm)
        head = dict(table=table, seed=seed, arm=arm, step=step)
        curve = tracks[job][:step//25+1]
        score = ref == labels
        assert total(score[:M]) == curve[-1]["practice"]
        assert total(score[M:grid.FIRST]) == curve[-1]["monitor"]
        if kind == grid.KINDS[0]:
            practice[(*job, step)] = total(score[:M])
            measures = old.measure(curve, total(score[grid.FIRST:]))
            stats["course"].append(dict(**head, **measures,
                ordinary=total(score[M:]), ordinary_rule=total(ref == truth),
                practice_rule=total(ref[:M] == truth[:M]),
                unchanged_label=total(labels[:M] == truth[:M]), ties=total(ref == N)))
            if step == 32000:
                stats["stability"].append(dict(**head, **old.stability(curve, measures)))
        l, r, u, v = edges
        for part, (lo, hi) in PANELS.items():
            tag = dict(**head, split=kind, panel=part)
            left = (lo <= u) & (u < hi)
            right = (lo <= v) & (v < hi)
            cond = left & (v < M)
            for label, idx, targets, preds in (
                ("held", left, u, a), ("practised", cond, v, b)):
                t, x = targets[idx], preds[idx]
                counts, exact = margins(t, x, l[idx], r[idx], truth, ref, labels)
                stats["panels"].append(dict(**tag, destination=label, **counts))
                store[(*uid, part, label)] = counts, exact
                if label == "held":
                    stats["specificity"].append(dict(**tag, **contrast(t, x, truth, ref, xy)))
            for label, idx in (("one", cond), ("two", left & right & (u < v))):
                counts = relations(u[idx], v[idx], a[idx], b[idx], truth, ref, labels)
                stats["rectangles"].append(dict(**tag, held=label, **counts))
                geometry[(*uid, part, label)] = counts
    assert len(stats["course"]) == 108 and len(stats["stability"]) == 36
    summary(stats, practice, store, geometry)
    return stats


def summary(stats, practice, store, geometry):
    def pct(x):
        return Fraction(x, 100)
    for part in PANELS:
        for step in (8000, 32000):
            structured, wrong_hits, both_gates = 0, 0, 0
            passed, specific = 0, 0
            for table in fc.TABLES:
                rows = []
                for seed in fc.STARTS:
                    def measure(arm, kind, label):
                        return store[table, seed, arm, step, kind, part, label]
                    def get(arm, kind="physical"):
                        return measure(arm, kind, "practised")
                    dec, a = get("permute")
                    raw, b = get("permute0")
                    fixed, c = get("permute", "random")
                    _, d = get("permute", "variance")
                    _, held = measure("permute", "physical", "held")
                    _, rand = measure("permute", "random", "held")
                    p = practice[table, seed, "permute", step]
                    q = practice[table, seed, "permute0", step]
                    regular = geometry[table, seed, "rule", step, "physical", part, "two"]
                    assert regular["n"]
                    rule_dual = Fraction(regular["dual"], regular["n"])
                    assert fixed["retained"] == dec["retained"]
                    covered = min(dec["retained"], raw["retained"]) >= 270
                    trained = min(p, q) >= 297
                    repeat = held["repeat"]
                    margin = None if repeat is None else repeat-rand["repeat"]
                    own_gate = repeat is not None and repeat >= pct(60)
                    wide_gate = margin is not None and margin >= pct(20)
                    strong = rule_dual > pct(90)
                    gain = a["clean"]-b["clean"]
                    gap = a["clean"]-c["clean"]
                    x = held["rule"]
                    single = (a["clean"] >= pct(75) and gain >= pct(40) and x <= pct(15)
                              and covered and trained)
                    rows.append((a["clean"], gain, x, gap, covered, trained, single))
                    structured += int(strong)
                    wrong_hits += int(own_gate)
                    both_gates += int(own_gate and wide_gate)
                    stats["paired"].append(dict(panel=part, step=step, table=table, seed=seed,
                        practice_decay=p, practice_zero=q, targets_decay=dec["retained"],
                        targets_zero=raw["retained"], clean_decay=ppm(a["clean"]),
                        clean_zero=ppm(b["clean"]), diff=ppm(gain), random=ppm(c["clean"]),
                        advantage=ppm(gap), variance=ppm(d["clean"]), forward=ppm(x),
                        repeat=ppm(repeat), random_repeat=ppm(rand["repeat"]), lead=ppm(margin),
                        sixty=int(own_gate), twenty=int(wide_gate), dual=ppm(rule_dual),
                        strong=int(strong), meets_all=int(single), split_specific=int(gap >= pct(30))))
                rec, inc, held, dr, covered, trained, singles = zip(*rows)
                fields = (median(rec) >= pct(75), median(inc) >= pct(40),
                          median(held) <= pct(15), all(covered), all(trained))
                ok = int(all(fields))
                split = int(median(dr) >= pct(30))
                passed += ok
                specific += split
                stats["gates"].append(dict(panel=part, step=step, table=table,
                    recovery=ppm(median(rec)), gain=ppm(median(inc)), cyclic=ppm(median(held)),
                    split=ppm(median(dr)), coverage=sum(covered), mastered=sum(trained),
                    individual=sum(singles), rec_ok=int(fields[0]), inc_ok=int(fields[1]),
                    held_ok=int(fields[2]), table_ok=ok, split_ok=split))
            stats["decisions"].append(dict(panel=part, step=step,
                tables=passed, split=specific, robust=int(passed == 3),
                distinct=int(specific == 3), structured=structured,
                sixty=wrong_hits, both=both_gates, positive=int(structured >= 8),
                secondary=int(wrong_hits < 9)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--write", action="store_true")
    opts = arg.parse_args()
    scores = grade()
    for label, rows in scores.items():
        grid.save(label, rows, opts.write, per=1250)
    for row in scores["decisions"]:
        print(row)
