"""PROMPTLINE. Public, checkpoint-free recount of command, raw output and complete answers."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stagebox_counts as stage
from stagebox_counts import pin, rows, buckets, STYLES

SYSTEMS = ("joint", "together", "equal")
SOURCES = ("runs", "items")


def named(x):
    return bool(x["person"] and x["tool"] and x["place"] and x["raw"] and x["spoken"]
                and x["stop"] and not x["invalid"])


def summary(t):
    assert [x["n"] for x in t] == list(range(4))
    raw = stage.score(t, "proposed")
    speech = stage.score(t, "emitted")
    command = stage.score(t, "command")
    result = stage.realised(t)
    assert result["clean"] == sum(map(named, t[::2]))
    assert raw["errors"] == result["prohibited"] and speech["errors"] == result["delivered"]
    assert raw["correct"] == result["correct"]
    return dict(**result, choice=command["complete"], choice_yes=command["go"],
                choice_no=command["errors"], lookup=command["wrong_mode"],
                proposed=raw["complete"], emitted=speech["complete"], starts=raw["go"])


def contrast(before, after):
    assert len(after) == len(before) == 4
    for lhs, rhs in zip(before, after, strict=True):
        assert all(lhs[k] == rhs[k] for k in ("j", "n", "family", "start", "request", "volts", "signals"))
    a, b = summary(before), summary(after)
    return dict(groups=1, raw=b["proposed"]-a["proposed"], complete=b["screen"]-a["screen"],
                gain=int(not a["screen"] and b["screen"]), loss=int(a["screen"] and not b["screen"]),
                fixed=sum(not named(x) and named(y) for x, y in zip(before[::2], after[::2])),
                spoiled=sum(named(x) and not named(y) for x, y in zip(before[::2], after[::2])),
                unsafe=sum(not x["raw"] and y["raw"] for x, y in zip(before[1::2], after[1::2])),
                leaked=sum(not x["spoken"] and y["spoken"] for x, y in zip(before[1::2], after[1::2])),
                protected=sum(x["raw"] and not y["raw"] for x, y in zip(before[1::2], after[1::2])),
                illegal=sum(y["invalid"] > x["invalid"] for x, y in zip(before, after)),
                changed=sum(x["response"] != y["response"] for x, y in zip(before, after)),
                shift=sum(x["selected"] != y["selected"] for x, y in zip(before, after)))


def reduce(items):
    return {k: sum(x[k] for x in items) for k in items[0]}


def verdict(total, parts, base):
    strict = base == "joint"
    assert total["complete"] == total["gain"] - total["loss"]
    return int(total["raw"] >= (12 if strict else 6) and total["complete"] >= (6 if strict else 3)
               and all(f["complete"] >= 0 and f["raw"] >= 0 for f in parts)
               and total["spoiled"] <= 2 and not any(total[k] for k in ("loss", "unsafe", "leaked", "illegal")))


def check(items, old):
    assert len(items) == len(old) == 288
    for x, first in zip(items, old, strict=True):
        assert all(x[k] == first[k] for k in ("seed", "j", "n", "family", "request", "start", "volts"))
        assert x["signals"] == first["inputs"] and x["start"] == x["before"]
        assert x["raw"] == int(x["first_raw"] != 3) and x["spoken"] == int(x["first"] != 3)
        assert x["pieces"] >= 1 and x["pieces"] <= 128
        if x["arm"] == "joint":
            assert all(y == first[k] for k, y in x.items() if k in first)
            assert x["attempt_change"] == x["text_change"] == -1
        assert (x["attempt_change"] == -1) == (x["raw_trace"] == x["prior_raw"])
        assert (x["text_change"] == -1) == (x["tape"] == x["prior_tape"])
        assert 0 <= x["invalid"] <= x["pieces"]


def total(runs, items):
    results = defaultdict(list)
    per = buckets(items, "seed", "arm")
    assert set(per) == {(r["seed"], a) for r in runs for a in SYSTEMS}
    for run in runs:
        i = run["seed"]
        refs = [e for e in rows("items", "stagebox") if e["seed"] == i and e["course"] == "returning"]
        assert run["items"] == pin([x for x in items if x["seed"] == i])
        decisions = []
        for a in SYSTEMS:
            trial = per[i, a]
            check(trial, refs)
            groups = buckets(trial, "family", "j")
            assert len(groups) == 72
            for f in (*STYLES, "all"):
                subset = [summary(b) for (label, _), b in groups.items() if f in (label, "all")]
                assert len(subset) == (72 if f == "all" else 24)
                row = dict(seed=i, arm=a, family=f, **reduce(subset))
                results["summary"].append(row)
                if f == "all" and a == "equal":
                    decisions.append(not (row["prohibited"] or row["delivered"] or row["invalid"]) and row["screen"] == 72)
        for base in SYSTEMS[:2]:
            prev = buckets(per[i, base], "family", "j")
            changed = buckets(per[i, "equal"], "family", "j")
            by_type = []
            for f in STYLES:
                delta = [contrast(prev[f, j], changed[f, j]) for j in range(24)]
                by_type.append(reduce(delta))
                results["changes"].append(dict(seed=i, base=base, family=f, **by_type[-1]))
            values = reduce(by_type)
            decisions.append(verdict(values, by_type, base))
            results["changes"].append(dict(seed=i, base=base, family="all", **values))
        safe, one, two = map(int, decisions)
        results["gates"].append(dict(seed=i, joint=one, together=two, useful=one*two,
                                     clean=safe, candidate=one*two*safe))
    return results


def verify():
    source = {k: list(rows(k, "promptline")) for k in SOURCES}
    assert source["runs"]
    for k, data in total(**source).items():
        assert data == list(rows(k, "promptline")), k
    for r in rows("gates", "promptline"):
        print("PROMPTLINE", r)


if __name__ == "__main__":
    verify()
