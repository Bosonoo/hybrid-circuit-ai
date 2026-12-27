"""Rerun the four paired training comparisons from public BREAKWATER records."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_breakwater_public import table, check

ARMS = ("even", "settle", "tight", "joint")
SEEDS = (1, 2, 3)


def verify():
    check()
    curve = {(i, a): {} for a in ARMS for i in SEEDS}
    for row in table("course"):
        dest = curve[row["seed"], row["arm"]]
        assert row["step"] not in dest
        dest[row["step"]] = {k: v for k, v in row.items() if k != "arm"}
    snaps = list(table("backups"))
    for i in SEEDS:
        for n, arms in ((8000, ARMS), (32000, ARMS[:2]), (32000, ARMS[2:])):
            rows = [v for v in snaps if v["seed"] == i and v["step"] == n and v["arm"] in arms]
            assert sorted(x["arm"] for x in rows) == sorted(arms)
            for k in ("series", "moments", "model"):
                assert len({v[k] for v in rows}) == 1
            for t in range(0, n + 1, 25):
                assert all(curve[i, a][t] == curve[i, arms[0]][t] for a in arms[1:])
    scores = {(v["seed"], v["arm"]): v for v in table("change")}
    assert set(scores) == set(curve)
    promoted = []
    for label, src, dst in (("cool", "even", "settle"), ("cool", "tight", "joint"),
                            ("clip", "even", "tight"), ("clip", "settle", "joint")):
        dif = [scores[i, dst]["reserved"] - scores[i, src]["reserved"] for i in SEEDS]
        flips = [scores[i, dst]["delayed"] - scores[i, src]["delayed"] for i in SEEDS]
        win = flips.count(1) >= 2 and -1 not in flips and min(dif) >= -2
        if win:
            promoted.append((src, dst))
        print(label, src, dst, "reserved gains", dif, "pass changes", flips, "prefer", win)
    print("All matched prefixes verified. Route comparisons only.", promoted)
    return promoted


def test_match():
    assert verify() == [("even", "settle"), ("even", "tight")]


if __name__ == "__main__":
    test_match()
