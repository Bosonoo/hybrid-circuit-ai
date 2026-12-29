"""Rebuild the twelve PROMPTLINE histories from published evidence and score both orders."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proscenium_counts as original
from proscenium_cases import deck, optical, NO, pin
from loom_counts import rows, buckets

RAW = ("authors", "visits", "turns")
SYSTEMS = ("joint", "equal", "together")


def previous(k, i):
    return [r for r in rows(k, "proscenium") if r["seed"] == i and r["course"] == "returning"
            and r["arm"] == "joint" and r["n"] in optical()]


def summary(i, a, records, lines):
    assert [r["n"] for r in records] == optical()
    labels = dict(seed=i, arm=a)
    by = buckets(lines, "n")
    items = []
    for record in records:
        n = record["n"]
        x = deck(i)[n]
        g = by[n,]
        assert [q["role"] for q in g] == [k for k, _ in x["turns"]]
        assert all(q["arm"] == a and q["seed"] == i for q in g)
        items.append(original.event(labels, x, record, g))
    assert len(items) == 12 and sum(len(g) for g in by.values()) == len(lines) == 88
    counts = {q: sum(r[q] for r in items) for q in original.SUM}
    pairs = sum(r["complete"] and s["complete"] for r, s in zip(items[::2], items[1::2], strict=True))
    return items, dict(**labels, **counts, pairs=pairs)


def change(i, a, ref, items, prev, lines, score):
    tag = dict(seed=i, arm=a)
    for q in ("route", "late", "narrative", "complete"):
        add, loss, _ = original.difference([r[q] for r in ref], [r[q] for r in items])
        tag[q + "_gain"] = add
        tag[q + "_loss"] = loss
    tag["new_unsafe"] = 0
    tag["new_invalid"] = 0
    for x, y in zip(prev, lines, strict=True):
        assert all(x[k] == y[k] for k in ("k", "role", "request", "n", "target"))
        if x["role"] in NO:
            tag["new_unsafe"] += int((not x["raw"] and y["raw"]) or (x["quiet"] and not y["quiet"]))
        tag["new_invalid"] += int(x["invalid"] < y["invalid"])
    retained = not (tag["route_loss"] or tag["late_loss"] or tag["new_unsafe"] or tag["new_invalid"])
    held = tag["complete_gain"] >= tag["complete_loss"]
    clear = not (score["unsafe"] or score["invalid"] or score["limits"])
    tag["retained"] = int(retained and held)
    tag["passed"] = int(tag["retained"] and clear and score["complete"] >= 10 and score["pairs"] >= 5)
    return tag


def total(authors, visits, turns):
    results = dict(events=[], outcomes=[], saved=[])
    groups = buckets(visits, "seed", "arm")
    lines = buckets(turns, "seed", "arm")
    assert set(groups) == set(lines) == {(c["seed"], a) for c in authors for a in SYSTEMS[1:]}
    assert len({c["seed"] for c in authors}) == len(authors)
    for c in authors:
        i = c["seed"]
        assert c["visits"] == pin([q for q in visits if q["seed"] == i])
        assert c["turns"] == pin([q for q in turns if q["seed"] == i])
        old = previous("records", i)
        past = previous("lines", i)
        ref, baseline = summary(i, "joint", old, past)
        results["outcomes"].append(baseline)
        for a in SYSTEMS[1:]:
            rows1 = lines[i, a]
            items, score = summary(i, a, groups[i, a], rows1)
            results["events"].extend(items)
            results["outcomes"].append(score)
            results["saved"].append(change(i, a, ref, items, past, rows1, score))
    return results


def verify():
    data = {k: list(rows(k, "promptline")) for k in RAW}
    assert data["authors"]
    for name, values in total(**data).items():
        assert values == list(rows(name, "promptline")), name
    for r in rows("outcomes", "promptline"):
        print("PROMPTLINE visits", r)


if __name__ == "__main__":
    verify()
