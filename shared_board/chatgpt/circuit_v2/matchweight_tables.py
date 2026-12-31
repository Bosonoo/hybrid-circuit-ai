"""Fast arithmetic-only checks and tables for the MATCHWEIGHT note."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.resolve()))
from factortable_layout import load

RULES = ("paired", "away", "dominated", "hard")
PANELS = [k + str(s) for k in "GHIJKL" for s in (1, 2, 3)]
COLUMNS = ("main", "other", "main_only", "other_only", "both")


def group(x):
    return x["panel"], x["rule"], int(x["k"])


def recount():
    key = "matchweight_"
    sets = {}
    for name in ("summary", "local"):
        rows = list(load(key + name))
        v = {group(row): row for row in rows}
        assert len(v) == len(rows) == 288
        sets[name] = v
        print(name, *COLUMNS, "panels_with_control_only_subset")
        for rule in RULES:
            for k in (1, 2, 3, 4):
                subset = [v[p, rule, k] for p in PANELS]
                totals = [sum(int(r[q]) for r in subset) for q in COLUMNS]
                count = sum(int(r["other_only"]) > 0 for r in subset)
                print(rule, k, *totals, count)
                assert all(int(r["main_only"]) > 0 for r in subset)
                if k == 4:
                    assert count == totals[3] == totals[4] == 0
                    assert totals[0] == totals[1] + totals[2]
    s, l = sets["summary"], sets["local"]
    assert len({(p, r, k) for p, r, k in s if s[p, r, k]["other_only"] != "0"}) == 163
    summary = Counter()
    controls = Counter()
    arms = {}
    for a in load(key + "controls"):
        g = group(a)
        b = s[g]
        assert a["main"] == b["main"] and a["occurrences"] == b["occurrences"]
        # Failure of a particular control to cover a subset is weaker than
        # failure of all controls. The inclusion reverses for its successes.
        assert int(a["other_only"]) <= int(b["other_only"])
        assert int(a["main_only"]) >= int(b["main_only"])
        assert int(a["other"]) <= int(b["other"])
        controls[g] += 1
        arms.setdefault(g, set()).add((a["decay"], a["split"]))
        if g[1:] == ("paired", 4):
            summary[g[0], a["decay"], a["split"]] += int(a["other"])
    assert len(controls) == 288
    assert all(controls[g] == len(arms[g]) == 43 for g in s)

    examples = list(load(key + "examples"))
    present = {(group(a), a["side"]) for a in examples}
    required = {(g, side) for g, v in s.items() for side, col in
                (("gain", "main_only"), ("loss", "other_only")) if int(v[col])}
    assert len(present) == len(examples) and present == required
    overlap = list(load(key + "overlap"))
    cited = Counter()
    local = Counter()
    distinct = set()
    for r in overlap:
        label = r["panel"]
        cells = tuple(int(r[f]) for f in ("first_row", "second_row", "first_col", "second_col"))
        block = (label[0], int(r["block"]), *cells)
        assert block not in distinct
        distinct.add(block)
        m = tuple(map(int, r["matching"].split(".")))
        assert len(set(m)) == len(m) == 23 and set(cells) <= set(m)
        local[label] += 1
        cited[label, r["decay"], r["split"]] += int(r["extensions"])
    assert +summary == cited
    assert len(distinct) == 10 and sum(cited.values()) == 8811
    print("Panel occurrences main_4 any_other_4 other_only_3 tuples main_4 any_other_4 other_only_3")
    den, reduced = 0, 0
    for p in PANELS:
        q, h = s[p, "paired", 4], l[p, "paired", 4]
        assert int(h["other"]) == local[p]
        assert int(q["other"]) == sum(c for (g, _, _), c in cited.items() if g == p)
        print(p, q["occurrences"], q["main"], q["other"], s[p, "paired", 3]["other_only"],
              h["tuples"], h["main"], h["other"], l[p, "paired", 3]["other_only"])
        den += int(q["occurrences"])
        reduced += int(h["tuples"])
    print("Totals", den, reduced)
    assert den == 152079120 and reduced == 34749


if __name__ == "__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("Use python -I -B -S with assertions enabled")
    recount()
