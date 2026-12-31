"""Make symbolic INKRELAY case records from authenticated private receipts."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkrelay_count as score
import inkrelay_run as run
from test_cabshift_public import stamp as old_hash
from inkveil_scores import digest, load


def sample(log, trace, person, keys):
    """Within a history preserve equality of unmasked winners across arms.

    Equality labels restart on every recipient. No raw non-station token is
    released. Ties retain their status independently of equality.
    """
    assert len(trace["outputs"]) == len(run.TASKS)
    seen = {}
    answer = []
    pos = 0
    for channel in score.LABELS:
        raw, lead, full, top, low = ([] for _ in range(5))
        for d in score.RANGE:
            assert run.TASKS[pos] == (channel, d)
            v = trace["outputs"][pos]
            assert len(v) == 6 and all(type(i) is int for i in v)
            assert all(x in (0, 1) for x in v[1::2])
            assert all(0 <= x < 4096 for x in v[::2])
            pos += 1
            raw.append(score.unmask(v[0], v[1], keys))
            lead.append(score.unmask(v[2], v[3], keys))
            full.append(run.o.parse(v, keys))
            hi, lo = divmod(seen.setdefault(v[0], len(seen)), 23)
            top.append(hi)
            low.append(lo)
        a, b, c, f, g = map(score.encode, (raw, lead, full, top, low))
        answer.append(dict(seed=log["seed"], arm=log["arm"], j=person["j"], channel=channel,
                           source=person["record"], unmasked=a, permitted=b, complete=c,
                           raw_a=f, raw_b=g))
    assert pos == len(run.TASKS)
    return answer


def one(src, out, seed, arm, old_row, histories):
    d = run.folder(out, seed, arm)
    files = [d / (phase + ".json") for phase in run.PHASES]
    a, b = map(load, files)
    p = a["proof"]
    main, trips, old = run.history(src, out, seed, arm, load, old_hash)
    assert p == b["proof"] and p["seed"] == seed and p["arm"] == arm
    assert old_hash(old) == p["control"] == old_row["proof"]
    assert p["writer"] == old_row["writer"] == main["ref"]["whole"]
    assert p["original"] == old_hash(trips)
    assert p["mask"] == trips["mask"] and p["calibration"] == old["calibration"]
    assert p["tasks"] == old_hash(run.TASKS) and p["code"] == run.fingerprint()
    keys = p["letters"]
    assert len(set(keys)) == len(keys) == 23 and keys == trips["alphabet"]
    assert all(8 <= v < 4096 for v in keys)
    log = dict(seed=seed, arm=arm, writer=p["writer"], original=p["original"],
               control=p["control"], environment=p["environment"], replay=1,
               peak=max(a["peak"], b["peak"]), maximum=max(a["maximum"], b["maximum"]),
               ticks=p["ticks"], seconds=a["seconds"] + b["seconds"],
               slower=max(a["seconds"], b["seconds"]), exam=digest(files[0]),
               repeat=digest(files[1]), calibration=old["calibration"]["contacts"],
               code=score.stamp(p["code"]), proof=score.stamp(p))
    values = []
    anchors = 0
    for j, (line, record, row) in enumerate(zip(p["records"], trips["records"]["original"],
                                                 histories, strict=True)):
        assert int(row["j"]) == j and old_hash(record) == row["record"]
        assert record["saved"] == row["state"]
        assert run.o.parse(record["replies"]["first"], keys) == int(row["first"])
        values.extend(sample(log, line, row, keys))
        anchors += line["anchors"]
    log["anchors"] = anchors
    log["release"] = score.stamp([[str(v) for v in r.values()] for r in values])
    return log, values


def main(src, out, write):
    assert run.RUNS == score.RUNS and run.CHANNELS == score.LABELS
    assert run.existing(out)[0] == 12
    runs = score.rows("runs", "inkveil")
    histories = score.rows("onward", "milepost")
    merged, full = [], []
    for seed, arm in run.RUNS:
        def match(t):
            return [x for x in t if (int(x["seed"]), x["arm"]) == (seed, arm)]
        old, = match(runs)
        entry, data = one(src, out, seed, arm, old, match(histories))
        merged.append(entry)
        full.extend(data)
    assert len(full) == 6 * 270 * 7
    score.table("runs", merged, 6, write)
    score.table("items", full, 945, write)
    print("INKRELAY two traversals for each of", len(merged), "fits with", len(full), "symbol rows")


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert sys.argv[3:] in ([], ["--write"])
    main(*map(Path, sys.argv[1:3]), bool(sys.argv[3:]))
