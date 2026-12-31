"""Read-only verification of the FOOTBRIDGE scalar failure report.

Only aggregate measures and the original hashes. Re-reading these cannot
establish what the front projections were. Use the trusted writer audit
with the original weights for the earlier steps.
"""
from pathlib import Path
import csv
import json
import math
import sys

ROOT = Path(__file__).resolve().parent / "metrics"
REPORT = "footbridge_status_001.csv"
ORDER = ("mapped", "rotated", "average")
FIELDS = "seed,arm,parent,step0,step128,step512,step1024,step2048,iterations,span,margin,weight,bias,rank,condition,send,weights,stage".split(",")


def rows(key):
    for name in sorted(ROOT.glob(key+"_???.csv")):
        with name.open(encoding="ascii", newline="") as f:
            yield from csv.DictReader(f)


def read(raw):
    """Convert the six JSON stdout records of footbridge_audit to rows."""
    obj = [json.loads(v) for v in raw.splitlines() if v.startswith("{")]
    assert len(obj) == 6 and obj[:3] == obj[:2:-1]
    assert [x["seed"] for x in obj[:3]] == [1, 2, 3]
    for x in obj[:3]:
        g = x["gate"]
        assert g["steps"] == 2048 and len(g["path"]) == 5
        assert g["initial_min"] == g["path"][0] and g["last_min"] == g["path"][-1]
        assert [c["mode"] for c in x["checks"]] == list(ORDER)
        base = [g.get(q, "") for q in ("gap", "peak_weight", "peak_bias")]
        for c in x["checks"]:
            other = [c.get(q, "") for q in ("rank", "condition", "peak_send", "fingerprint")]
            data = [x["seed"], c["mode"], x["parent"], *g["path"], g["steps"], g["last_min"],
                    *base, *other, c["stage"]]
            yield dict(zip(FIELDS, map(str, data), strict=True))


def verify(records):
    parents = {r["seed"]:r["whole"] for r in rows("milepost_runs") if r["arm"] == "named"}
    assert parents == {r["seed"]:r["writer"] for r in rows("inkveil_runs") if r["arm"] == "named"}
    old = {(r["seed"], r["arm"]):r for r in rows("footbridge_fits")}
    assert [(v["seed"], v["arm"]) for v in records] == [(i, a) for i in "123" for a in ORDER]
    common = {}
    seen = set()
    for v in records:
        i, arm = v["seed"], v["arm"]
        assert list(v) == FIELDS and parents[i] == v["parent"]
        assert v["iterations"] == "2048" and v["span"] == v["step2048"]
        same = [v[q] for q in FIELDS[2:15]]
        assert common.setdefault(i, same) == same
        assert all(math.isfinite(float(v[q])) for q in FIELDS[3:16] if v[q])
        key = i, arm
        if float(v["span"]) <= 1e-9:
            status = "trigger"
            assert not any(v[q] for q in FIELDS[10:17])
        else:
            assert float(v["margin"]) > 10 and v["rank"] == "23" and 1 <= float(v["condition"]) < 1e6
            limit = max(float(v[k]) for k in ("bias", "weight", "send"))
            status = "coefficient" if limit > 10000 else "accepted"
            if status == "accepted":
                earlier = old[key]
                for k in ("weights", "parent", "rank"):
                    assert v[k] == earlier[k]
                for k in ("condition", "margin"):
                    assert math.isclose(float(v[k]), float(earlier[k]), rel_tol=1e-6)
                assert math.isclose(limit, float(earlier["absolute"]), rel_tol=1e-6)
                seen.add(key)
        assert v["stage"] == status and (status == "accepted" or not v["weights"])
    assert seen == set(old)
    print("FOOTBRIDGE", [(r["seed"], r["stage"]) for r in records[::3]])
    assert len(seen) < 9
    print("BRIDGECODE closed, missing calibrations", 9-len(seen))


if __name__ == "__main__":
    assert sys.flags.isolated and __debug__ and sys.argv[1:] in ([], ["--write"], ["--compare"])
    if len(sys.argv) == 2:
        values = list(read(sys.stdin.read()))
        verify(values)
        if sys.argv[1] == "--write":
            with (ROOT/REPORT).open("x", encoding="ascii", newline="") as out:
                writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(values)
        assert values == list(rows("footbridge_status"))
    else:
        verify(list(rows("footbridge_status")))
