"""Recount published scores with only the experiment CSVs, no Torch or private data."""
import csv
from pathlib import Path

ROOT = Path(__file__).absolute().parent/"metrics"
ARMS = ("neutral", "fixed", "yoked", "live")


def rows(table):
    with (ROOT/f"tutorbench_{table}_001.csv").open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def groups(records):
    result = {a:sorted((q for q in records if q["arm"] == a), key=lambda q:int(q["j"])) for a in ARMS}
    assert len(records) == 128
    for group in result.values():
        assert [int(q["j"]) for q in group] == list(range(32))
    return result


def check(fitted=True):
    caps = rows("teacher")
    assert len(caps) == 1
    teacher = caps[0]
    assert int(teacher["exact"]) >= .85*int(teacher["cases"])
    assert int(teacher["compatible"]) >= .98*int(teacher["cases"])
    assert int(teacher["both"]) >= .75*int(teacher["comparisons"])
    frozen = groups(rows("frozen"))
    learned = groups(rows("learned")) if fitted else {}
    references = frozen["live"]
    for arm in ARMS:
        for x, y in zip(frozen[arm], references, strict=True):
            assert all(x[f"{k}_{what}"] == y[f"{k}_{what}"] for k in ("donor","first","fresh")
                       for what in ("query","answer","state"))
            if x["hint"] == y["hint"]:
                assert all(x[k+"_state"] == y[k+"_state"] for k in ("retry","pause","delayed","changed"))
        if fitted:
            for x, y in zip(learned[arm], references, strict=True):
                assert x["fresh_query"] == y["fresh_query"]
    if not (ROOT/"tutorbench_summary_001.csv").exists():
        assert not fitted
        different = sum(a["hint"] != b["hint"] for a,b in zip(frozen["yoked"], references))
        print("TUTORBENCH initial snapshot only. Fitted model replay and reserve results pending.")
        print("Different hints", different, "of 32")
        for arm, data in frozen.items():
            print(arm, {tag:sum(int(r[tag+"_ok"]) for r in data)
                         for tag in ("first","retry","pause","delayed","changed","fresh")})
        for record in rows("contingency"):
            values = frozen[record["control"]]
            pairs = [(a, b) for a,b in zip(values, references)
                    if record["subset"] == "all" or a["hint"] != b["hint"]]
            key = record["phase"]+"_ok"
            assert len(pairs) == int(record["n"])
            assert sum(int(b[key]) > int(a[key]) for a,b in pairs) == int(record["live_only"])
            assert sum(int(b[key]) < int(a[key]) for a,b in pairs) == int(record["control_only"])
        print("Teacher overlap", [(r["group"], r["seen_ids"], r["probes"]) for r in rows("overlap")])
        return
    records = rows("summary")
    assert len(records) == (22 if fitted else 14)
    for row in records:
        stage = row["stage"]
        key = stage.removeprefix("updated_")
        data = learned if stage != key else frozen
        subset = data["live" if row["arm"] == "parent" else row["arm"]]
        bits = [int(x[key+"_ok"]) for x in subset]
        old = ("fresh" if stage in ("fresh","changed") or stage != key else "first")
        before = [int(x[old+"_ok"]) for x in references]
        after = [int(x[key+"_ok"]) for x in data["live"]]
        assert sum(bits) == int(row["right"]) and sum(bits[:24]) == int(row["count"])
        assert sum(bits[i]*bits[i+1] for i in range(0,16,2)) == int(row["opposed"])
        assert sum(bits[i]*bits[i+1] for i in range(16,24,2)) == int(row["same"])
        assert sum(b > a for a, b in zip(before, bits)) == int(row["repairs"])
        assert sum(b < a for a, b in zip(before, bits)) == int(row["spoils"])
        assert sum(b > a for a, b in zip(bits, after)) == int(row["live_repairs"])
        assert sum(b < a for a, b in zip(bits, after)) == int(row["live_spoils"])
        assert sum(1-int(x[key+"_ended"]) for x in subset) == int(row["caps"])
        assert sum(int(x[key+"_bad"]) > 0 for x in subset) == int(row["invalid"])
        if key == "delayed":
            assert sum(1-int(x["pause_ok"]) for x in subset) == int(row["unwanted"])
    for row in rows("complete"):
        bits = row["stage"].split("_")
        subset = (frozen if "retry" in bits else learned)[row["arm"]]
        joint = [int(all(int(x[k+"_ok"]) for k in row["stage"].replace("hold","pause").split("_")))
                 for x in subset]
        assert sum(joint) == int(row["complete"])
        assert sum(joint[i]*joint[i+1] for i in range(0,16,2)) == int(row["opposed"])
    if fitted:
        updates = rows("updates")
        assert len(updates) == 64
        for i in range(1,17):
            part = [r for r in updates if int(r["step"]) == i]
            assert set(r["arm"] for r in part) == set(ARMS)
            for key in ("targets","anchors","ticks","ignored","target_hash"):
                assert len(set(r[key] for r in part)) == 1
            assert all(float(r["gradient"]) > 0 for r in part)
        additional, reserve = rows("reserve"), rows("reserve_summary")
        assert len(additional) == 160 and len(reserve) == 5
        for rec in reserve:
            panel = [r for r in additional if r["arm"] == rec["arm"]]
            assert [int(r["j"]) for r in panel] == list(range(32))
            bits = [int(r["fresh_ok"]) for r in panel]
            assert sum(bits) == int(rec["right"])
            assert sum(bits[i]*bits[i+1] for i in range(0,16,2)) == int(rec["opposed"])
            assert sum(int(r["restored"]) for r in panel) == 6
        assert not {r["fresh_query"] for r in additional} & {r["fresh_query"] for r in references}
    for rec in rows("overlap"):
        assert int(rec["seen_ids"]) >= int(rec["seen_text"])
        assert int(rec["exact_seen"]) <= int(rec["seen_ids"])
        assert int(rec["exact_unseen"]) <= int(rec["probes"])-int(rec["seen_ids"])
    for rec in rows("contingency"):
        pairs = [r for r in frozen[rec["control"]] if rec["subset"] == "all"
                 or r["hint"] != references[int(r["j"])]["hint"]]
        assert int(rec["n"]) == len(pairs)
        label = rec["phase"]+"_ok"
        outcomes = [(int(r[label]), int(references[int(r["j"])][label])) for r in pairs]
        assert [outcomes.count(pair) for pair in ((0,0),(0,1),(1,0),(1,1))] == [
            int(rec[k]) for k in ("neither","live_only","control_only","both")]
    distinct = sum(a["hint"] != b["hint"] for a,b in zip(frozen["yoked"], references))
    assert all(int(q["distinct"]) == distinct for q in rows("decision"))
    print("TUTORBENCH verified", len(records), "summary rows", distinct, "different yoked and live hints")


if __name__ == "__main__":
    check((ROOT/"tutorbench_learned_001.csv").exists())
