"""SPURTRACK historical gate audit. Ordinary public result tables, no checkpoints.

Keep the older grader intact. Only its course fingerprint table, arm labels and
the public name of its 4096-slot counter differ. The primary contrast is scored
separately. No artificial Implied-vs-Named requirement in Agree-vs-Vary.
"""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import spurtrack as s
import spurtrack_count as test
import test_milepost_public as old


def derive(table):
    assert old.visit.c.hashdata(old.visit.held()) == old.FRESH
    assert len(table["runs"]) == 6 and len(table["trips"]) == 6
    data = dict(table)
    data["trips"] = []
    for x in table["trips"]:
        z = dict(x)
        z["changed_words"] = z.pop("origin_slots")
        data["trips"].append(z)
    before = old.study
    old.study = s
    out = defaultdict(list)
    try:
        for i in test.SEEDS:
            lessons = []
            for a in test.ARMS:
                run, = test.subset(table["runs"], i, a)
                trip, = test.subset(table["trips"], i, a)
                assert int(run["steps"]) == 1024 and int(run["resumed"]) == 10
                assert int(run["state"]) == 28197 and int(run["active"]) == 4524288
                assert int(run["size"]) == 52464160 and int(run["hot"]) < 86
                assert int(run["peak"]) <= 13*2**29
                lessons.append(trip)
                assert (int(trip["explicit"]), int(trip["reference"]), int(trip["redirects"])) == (
                    2048, 2048, 682*int(a == "vary"))
                for key in ("selection", "cuts", "shared"):
                    assert trip[key] == s.DIGESTS[key][i-1]
                results, _ = old.grade(data, i, a)
                for key, rows in results.items():
                    out[key].extend(rows)
            u, v = lessons
            assert u["writer"] != v["writer"] and u["lesson"] != v["lesson"]
            assert all(u[k] == v[k] for k in
                       ("shared", "episodes", "cases", "onward", "script", "selection", "cuts"))
    finally:
        old.study = before
    return out


def main(write):
    old.check()
    results = derive({k: test.r.rows(k, test.FAMILY) for k in old.TABLE})
    for name, rows in results.items():
        test.table(name, rows, 512, write)
    print("SPURTRACK verified", len(results["transfer"]), "sets of earlier scores")


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert sys.argv[1:] in ([], ["--write"])
    main(len(sys.argv) == 2)
