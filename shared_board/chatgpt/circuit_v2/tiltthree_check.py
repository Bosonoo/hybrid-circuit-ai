"""TILTTHREE. Compare all registered shapes with integer enclosures."""
import csv
import io
import sys
import time
import argparse
from collections import defaultdict, Counter
from hashlib import sha256
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tiltthree as t
from tiltthree import order, s

METRICS = HERE/"metrics"
BINS = ("above", "identity", "below", "overlap")
NAMES = ("own", "at_thirds")
SPECIAL = t.special()


def text(v):
    return ".".join(map(str, v))


def digest(items):
    return sha256(repr(sorted(items)).encode("ascii")).hexdigest()


def store(label, rows, keys, write):
    """Deterministic, size-limited shards. Verification never edits the archive."""
    rows.sort(key=lambda q: tuple(q[k] for k in keys))
    assert rows and len({tuple(q[k] for k in keys) for q in rows}) == len(rows)
    result = {}
    def line(values):
        out = io.StringIO()
        csv.writer(out, lineterminator="\n").writerow(values)
        return out.getvalue().encode("ascii")

    header = line(rows[0].keys())
    packet = bytearray(header)
    def collect():
        assert len(packet) <= 920000
        name = "tiltcut_three_"+label+"_%03d.csv" % (len(result)+1)
        result[name] = bytes(packet)

    for row in rows:
        assert row.keys() == rows[0].keys() and list(row) == list(rows[0])
        record = line(row.values())
        if len(packet)+len(record) > 920000:
            collect()
            packet = bytearray(header)
        packet.extend(record)
    collect()
    for name, raw in result.items():
        p = METRICS/name
        if write and not p.exists():
            with p.open("xb") as out:
                out.write(raw)
        assert p.read_bytes() == raw
        print(name, len(raw), sha256(raw).hexdigest(), flush=True)
    return sum(map(len, result.values())), set(result)


def capgrid(reverse, tick):
    rows, conflicts = [], []
    for n, m in order(t.design(), reverse):
        tick()
        r = m.bit_length()-1
        full = t.candidates(n, m, reverse)
        plain = t.candidates(n, m, reverse, True)
        two = t.candidates(n, m, reverse, count=2)
        for key, result in (("full", full), ("plain", plain), ("two", two)):
            for left, right in result.ambiguous:
                conflicts.append(dict(n=n, m=m, version=key, left=text(left), right=text(right),
                                      exact_grid=int(t.score(left, reverse).low ==
                                            t.score(left, reverse).high ==
                                            t.score(right, reverse).low ==
                                            t.score(right, reverse).high)))
        pattern = text(full.patterns[0]) if len(full.patterns) == 1 else "-"
        j, extra = SPECIAL.get((n, m), (0, 0))
        bounds = {}
        for key, best in (("full", full), ("plain", plain), ("two", two)):
            bounds[key+"_low"], bounds[key+"_high"] = t.report(best.value, r)
        cases = ";".join(text(v) for v in full.labels)
        rows.append(dict(n=n, m=m, d=n-r, r=r, j=j, extension=extra,
                         terms=full.total, unique_shapes=full.unique, top=len(full.patterns),
                         labels=cases, best=pattern, dropped=t.compare_best(full, plain),
                         thirds=t.compare_best(full, two), **bounds))
        assert rows[-1]["thirds"] != "below" and rows[-1]["dropped"] != "below"
    print("Cap cases", len(rows), sum(x["terms"] for x in rows), "labels",
          sum(x["unique_shapes"] for x in rows), "unique within case",
          "unresolved tops", sum(x["top"] > 1 for x in rows),
          "band intersections", len(conflicts),
          "thirds", Counter(x["thirds"] for x in rows),
          "effect of 2/3", Counter(x["dropped"] for x in rows), flush=True)
    return rows, conflicts


def costs(n, reverse, tick):
    records = defaultdict(list)
    explicit = []
    total = 0
    for v in s.grid(n, 6, reverse):
        total += 1
        if total % 512 == 0:
            tick()
        m = s.choose_ways(v) if reverse else s.ways(v)
        assert m == (s.ways(v) if reverse else s.choose_ways(v))
        if n < m.bit_length()+4:
            continue
        score = t.score(v, reverse)
        assert s.compare(score, s.answer(v, reverse)) == 0
        for extra in order((0, 100), reverse):
            shifted = (v[0]+extra, *v[1:])
            quota = m << extra
            assert s.choose_ways(shifted) == quota
            r = quota.bit_length()-1
            band = t.score(shifted, reverse)
            assert band == tuple(i << extra for i in score)
            best = t.candidates(n+extra, quota, reverse)
            kind = t.status(shifted, band, best)
            if kind in ("above", "overlap"):
                explicit.append(dict(n=n, m=m, extra=extra, shape=text(v), status=kind,
                                     low=t.report(band, r).low, high=t.report(band, r).high))
            records[m, extra].append((v, kind, *t.report(band, r)))
    assert total == comb(n+6, 6)
    rows = []
    for (m, extra), items in records.items():
        assert len({v for v, *_ in items}) == len(items)
        counts = Counter(k for v, k, _, _ in items)
        free = Counter(k for v, k, _, _ in items if v[0] > 0)
        best = t.candidates(n+extra, m << extra, reverse)
        labels = ";".join(text(q) for q in best.labels)
        cap = t.report(best.value, m.bit_length()-1+extra)
        rows.append(dict(n=n, m=m, extra=extra, shapes=len(items),
                         **{k: counts[k] for k in BINS},
                         **{"free_"+k: free[k] for k in BINS},
                         labels=labels, best_low=max(x[2] for x in items),
                         best_high=max(x[3] for x in items), target_low=cap.low,
                         target_high=cap.high, sha256=digest(items)))
    return total, rows, explicit


def classify(v, prop, trial, goal):
    result = s.compare(trial, goal)
    if result:
        return "above" if result == 1 else "below"
    if v == prop:
        return "identity"
    if trial.low == trial.high == goal.low == goal.high:
        return "exact_tie"
    return "overlap"


def vertex_checks(h, reverse, tick):
    vectors = list(t.vertices(h, reverse))
    assert len(set(vectors)) == comb(h+3, 3)
    counts = {v: t.vertex_ways(v) for v in vectors}
    results = []
    for q in order(range(1, t.size3(h)+1), reverse):
        tick()
        prop = t.family(3, h, q, 0)
        y = s.stationary(prop, reverse)
        goal = s.objective(prop, *y)
        trials = []
        for v in vectors:
            if counts[v] > q:
                continue
            # In addition to the individually optimized value compare
            # at the proposed tilt as in the last step of the proof.
            band = t.score(v, reverse)
            at = s.objective(v, *y)
            kinds = (classify(v, prop, band, goal), classify(v, prop, at, goal))
            assert not (kinds[0] == "above" and kinds[1] == "below")
            trials.append((v, *kinds, *s.decimal(band), *s.decimal(at)))
        parts = {}
        for j, mode in enumerate(NAMES, start=1):
            counts_here = Counter(x[j] for x in trials)
            assert counts_here["identity"] == 1
            for flag in (*BINS, "exact_tie"):
                parts[mode+"_"+flag] = counts_here[flag]
            best_min, best_max = 1+2*j, 2+2*j
            parts[mode+"_low"] = max(x[best_min] for x in trials)
            parts[mode+"_high"] = max(x[best_max] for x in trials)
            for flag in ("above", "overlap"):
                parts[mode+"_"+flag+"_shapes"] = ";".join(sorted(text(x[0]) for x in trials if x[j] == flag))
        results.append(dict(h=h, q=q, members=len(trials), a=prop[2], z=prop[4],
                            ratio_over_91=int(100*prop[2] >= 91*h),
                            target_low=s.decimal(goal).low, target_high=s.decimal(goal).high,
                            **parts, sha256=digest(trials)))
    return results


def main(reverse=False, write=False):
    assert __debug__ and not (reverse and write)
    t0 = time.monotonic()
    def tick():
        if time.monotonic()-t0 > 1800:
            raise TimeoutError("Finite check limit")

    result = {}
    for stage in order(("caps", "costs", "vertices"), reverse):
        rows, details = [], []
        if stage == "caps":
            rows, conflicts = capgrid(reverse, tick)
            result[stage] = rows, ("n","m")
            if conflicts:
                result["conflicts"] = conflicts, ("n","m","version","left","right")
        elif stage == "costs":
            examined = 0
            for n in order(range(9, 17), reverse):
                number, summary, more = costs(n, reverse, tick)
                examined += number
                rows.extend(summary)
                details.extend(more)
                print("Cost grid", n, number, len(more), round(time.monotonic()-t0, 2), flush=True)
            result[stage] = rows, ("n","m","extra")
            if details:
                result["details"] = details, ("n","m","extra","shape")
            print("Enumerated", examined,
                  {k: sum(x[k] for x in rows) for k in ("shapes", *BINS)}, flush=True)
        else:
            for h in order(range(1, 19), reverse):
                rows.extend(vertex_checks(h, reverse, tick))
                tick()
            print("Vertex grid", len(rows), sum(x["members"] for x in rows),
                  {mode: {k: sum(x[mode+"_"+k] for x in rows)
                          for k in (*BINS, "exact_tie")} for mode in NAMES}, flush=True)
            result[stage] = rows, ("h","q")
        print(stage, round(time.monotonic()-t0, 2), flush=True)

    tick()
    names = set()
    total = 0
    for name, (rows, keys) in sorted(result.items()):
        length, used = store(name, rows, keys, write)
        total += length
        names.update(used)
        assert total < 32*1024*1024
    assert names == {f.name for f in METRICS.glob("tiltcut_three_*.csv")}
    tick()
    print("Seconds", time.monotonic()-t0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="only for initial record")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    main(args.reverse, args.write)
