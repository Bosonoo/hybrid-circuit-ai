"""Check R3I trial rows and motor decisions from the published bits."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
N = 192


def pct(x, n=192):
    return round(100*x/n, 3)


def validate(row):
    result = {}
    okay = []
    conjunction = [True]*(2*N)
    for key in ("O","S","W","E","I","cancel","swap"):
        if key not in row:
            continue
        q = row[key]
        steps = [v=="1" for v in q["flags"]]
        assert len(steps) == 2*N == len(q["contacts"])
        a, b = steps[:N], steps[N:]
        assert sum(a)==q["click"] and sum(b)==q["point"]
        assert sum(x and y for x,y in zip(a,b))==q["both"]
        assert q["contacts"].count("1")==q["touches"]
        if key != "swap":
            if key != "cancel":
                conjunction = [x and y for x, y in zip(conjunction, steps)]
            if key in ("S","W","cancel"):
                good = min(sum(a), sum(b)) >= .99*N and q["touches"]==0
                if key != "cancel":
                    both = sum(t==u=="1" for t,u in zip(row["O"]["flags"], q["contacts"]))
                    assert both==q["original_then_contact"]
                    result[key+"after"] = both
            else:
                good = min(sum(a), sum(b))>=.90*N and q["both"]>=.8*N
            assert good == row["decision"]["check"][key]
            okay.append(good)
        result[key] = pct(q["both"])
        result[key+"low"] = pct(min(sum(a), sum(b)))
        result[key+"contact"] = q["touches"]
    n = sum(a and b for a,b in zip(conjunction[:N],conjunction[N:]))
    assert n == row["decision"]["count"]
    assert (n >= .75*N and all(okay)) == row["decision"]["passed"]
    result["all_five"] = pct(n)
    result["all_n"] = n
    result["pass"] = int(row["decision"]["passed"])
    if "swap" in row:
        d = row["swap"]
        assert round(100*(row["I"]["both"]-d["both"])/N,4)==d["drop"]
        result["drop"] = d["drop"]
    return result


def collect(code):
    folder = ROOT / code
    rows = []
    seen = {}
    for s in "123":
        for arm in "CG":
            name = arm+s
            d = json.loads((folder/(name+".json")).read_text(encoding="utf-8"))
            fit = json.loads((folder/(name+"_fit.json")).read_text(encoding="utf-8"))
            assert fit["tag"] == name == d["tag"]
            assert d.get("ended", 0)>=d["started"] and d["count"]==N
            assert seen.setdefault(s, (fit["training"], d["sets"])) == (fit["training"], d["sets"])
            for model, unit in d["controls"].items():
                u = unit["U"]
                assert u["n"]==128 and u["ticks"]==3104 and u["messages"]==14
                passed = []
                for condition in ["original","fresh"]:
                    for timing in ["moving","waiting"]:
                        r = validate(unit[condition][timing])
                        passed.append(r["pass"])
                        rows.append(dict(model=arm+model, seed=s, panel=condition, timing=timing, **r,
                                         visits=u["complete"], quiet=u["quiet"], ink=u["false_ink"],
                                         trace=u["vision"]["start_and_finish_pct"], U=int(u["passed"])))
                assert (all(passed) and u["passed"]) == unit["passed"]
    keys = tuple(dict.fromkeys(k for r in rows for k in r))
    with (folder/"per_panel.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("checked", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("code", nargs="?", default="R3I")
    collect(parser.parse_args().code)
