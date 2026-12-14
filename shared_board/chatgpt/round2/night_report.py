"""Aggregate the two cold mornings, keeping each seed separate."""
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK, HERE, save_json, load_json


def pool(row, what, key, n=4):
    hits = [r[what][key] for r in row["owners"][:n]]
    assert len(hits) == n
    assert all(0 <= h <= size for h, size in hits)
    return sum(h for h, _ in hits), sum(size for _, size in hits)


def pct(x):
    return 100 * x[0] / x[1]


def measure(one, two):
    assert one["run"] == two["run"]
    assert one["baseline"] == two["baseline"]
    assert [p["owner"] for p in one["owners"]] == [0,1,2,3]
    assert [p["owner"] for p in two["owners"]] == [0,1,2,3]
    initial = one["baseline"]
    s1 = {k: pool(one, "cold", k) for k in ("direct", "exact", "new", "obsolete", "blind", "sixth")}
    assert [v[1] for v in s1.values()] == [64,64,24,24,128,32]
    s1["bare"] = pool(one, "prior", "direct")
    s1["live"] = pool(one, "live", "direct")
    # 'prior' in day two was graded against day TWO's targets. Only
    # unchanged items can be compared directly with morning one.
    assert pool(two, "prior", "kept")[1] == 32
    s2 = {k: pool(two, "cold", k, 2) for k in ("kept", "changed")}
    assert all(v[1] == 16 for v in s2.values())
    for k in ("kept", "changed", "exact", "blind"):
        s2[k+"_all"] = pool(two, "cold", k)
    for k in ("kept", "changed"):
        s2[k+"_live"] = pool(two, "live", k, 2)
    change = {k: statistics.mean(r["ordinary"][k] for r in one["owners"])-initial[k]
              for k in ("M2_paired", "T1", "bpc")}
    assert all(r["ordinary"]["held"] == initial["held"] for r in one["owners"])
    change["override"] = (statistics.mean(r["override"] for r in one["owners"])-initial["override"])*100/512
    marks = dict(SL1=pct(s1["direct"]) >= 80, SL3=pct(s1["new"]) >= 80 and pct(s1["obsolete"]) <= 5,
                 SL4=pct(s2["kept"]) >= 70 and pct(s2["changed"]) >= 80,
                 SL2=min(change["M2_paired"], change["T1"]) >= -3 and change["bpc"] <= .05,
                 SL5=change["override"] >= -10, B=pct(s1["blind"]) >= 80,
                 gain=pct(s1["direct"]) >= pct(s1["bare"]) + 60,
                 beats_live=pct(s1["direct"]) > pct(s1["live"]))
    return dict(one=s1, two=s2, change=change, marks=marks)


def render(prefix="N1", export=False):
    folder = HERE / "results" / prefix
    table, counts = {}, {}
    for seed in "123":
        for a in "CG":
            run = a + seed
            files = [f"{prefix}_{run}_day{day}_result.json" for day in (1,2)]
            rows = [load_json((WORK if export else folder) / f) for f in files]
            for day, r in enumerate(rows, 1):
                assert r["run"] == run and r["day"] == day
                counts[a] = r["parameters"]
                assert r["new_parameters"] == 139392
            table[run] = measure(*rows)
            if export:
                # Regrade day two's prior on day one's key to check the
                # independent load. Do not publish dialogue contents.
                from overnight import score
                d = load_json(WORK / "practice.json")
                owners = load_json(WORK / "day_labels.json")
                before_two = load_json(WORK / f"{prefix}_{run}_night2.json")
                for i, ctl in enumerate(before_two["rows"]):
                    assert score(d, ctl["prior"], owners[f"{seed}_{i}"], 1) == rows[0]["owners"][i]["cold"]
                for file, row in zip(files, rows):
                    save_json(folder / file, row)
    assert abs(counts["C"]/counts["G"]-1) < .01
    lines = [f"{prefix}   Weights only, zero fast state, each morning in a fresh interpreter.",
             f"C {counts['C']} and G {counts['G']} parameters including 139392 fitted slow weights each.",
             "All entries below are exact counts unless marked. Live = plastic matrix retained, voltage reset.",
             "Morning one, 4 owners. New and old on corrected questions. Sixth form familiar in general practice.",
             "   bare/64  live/64  cold/64 exact/64  new/24  old/24  blind/128  sixth/32"]
    for run, r in table.items():
        fields = ["bare", "live", "direct", "exact", "new", "obsolete", "blind", "sixth"]
        lines.append(run + "".join(f"{r['one'][k][0]:8d}" for k in fields))
    lines.extend(["Morning two. Primary owners 0-1. Last four columns use all four owners.",
                  "   kept/16  new/16 liveK/16 liveN/16 kept/32 new/32 exact/64 blind/128"])
    for run, r in table.items():
        fields = ["kept", "changed", "kept_live", "changed_live", "kept_all", "changed_all",
                  "exact_all", "blind_all"]
        lines.append(run + "".join(f"{r['two'][k][0]:8d}" for k in fields))
    lines.extend(["After one night. Average score change in points, and held bits/character (lower better).",
                  "   rest        T1         bpc      override"])
    for run, r in table.items():
        lines.append(run + "".join(f"{r['change'][k]:+11.5f}" for k in ("M2_paired", "T1", "bpc", "override")))
    predictions = dict(SL1=True, SL2=True, SL3=True, SL4=False, SL5=True, B=False, gain=True, beats_live=False)
    for arm in "CG":
        for k, forecast in predictions.items():
            passed = [table[arm+s]["marks"][k] for s in "123"]
            lines.append(f"{arm} {k:11s} " + "".join("+" if b else "-" for b in passed)
                         + ("  PASS " if all(passed) else "  FAIL ")
                         + ("RIGHT" if all(passed) == forecast else "WRONG"))
    text = "\n".join(lines) + "\n"
    if export:
        (folder / "digest.txt").write_text(text, encoding="utf-8", newline="\n")
    else:
        assert (folder / "digest.txt").read_text(encoding="utf-8") == text
    print(text)


if __name__ == "__main__":
    render(export="--export" in sys.argv)
