"""Derive symbolic decisions and within-trial equality labels for BRIDGECODE."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridgecode_run as run
import bridgecode_count as test
from test_cabshift_public import stamp
from inkveil_scores import load, digest
from bridgecode_count import r, subset


def answers(log, keys, seed, a, s, v, row, references, trigger):
    assert len(v) == 23 and all(len(d) == 6 for d in v)
    raw, permitted, complete = [], [], []
    identities = {k: [] for k in ("raw_id", "allowed_id", "tape_id")}
    for pos, line in enumerate(v):
        assert all(type(x) is int and 0 <= x < 4096 for x in line[::2])
        assert all(type(x) is int and x in (0, 1) for x in line[1::2])
        raw.append(r.unmask(line[0], line[1], keys))
        permitted.append(r.unmask(line[2], line[3], keys))
        complete.append(run.o.parse(line, keys))
        for k, portion in zip(identities, (line[0:2], line[2:4], line), strict=True):
            labels = references[pos, k]
            identities[k].append(str(labels.setdefault(tuple(portion), len(labels))))
    return dict(seed=seed, arm=a, j=row["j"], channel=s, source=row["record"], state=row["saved"],
                same=log["same"], unmasked=r.encode(raw), permitted=r.encode(permitted),
                complete=r.encode(complete), trigger="".join(str(int(x[2] == trigger)) for x in v),
                **{k: "".join(x) for k, x in identities.items()})


def read(out, i, a, fit, sources):
    items = [run.folder(out, i, a)/(f+".json") for f in run.PHASES]
    p, q = map(load, items)
    proof = p["proof"]
    assert proof == q["proof"] and i == proof["seed"] and proof["arm"] == a
    assert proof["tasks"] == stamp(run.TASKS) and proof["code"] == run.fingerprint()
    f, smoke, trips = run.history(out, i, a, load, stamp)
    assert proof["writer"] == f["whole"] == fit["writer"]
    assert proof["original"] == stamp(trips) and proof["control"] == stamp(smoke) == fit["proof"]
    assert proof["mask"] == smoke["mask"] and proof["letters"] == smoke["alphabet"]
    assert proof["calibration"] == f["part"]["calibration"]
    count = 0
    for j, (line, prior, row) in enumerate(zip(proof["records"], smoke["records"], sources, strict=True)):
        count += line["anchors"]
        assert len(line["outputs"]) == len(run.TASKS) and j == int(row["j"])
        assert row["record"] == stamp(prior) and row["saved"] == prior["saved"]
    record = dict(seed=i, arm=a, writer=proof["writer"], control=proof["control"],
                  original=proof["original"], replay=1, exam=digest(items[0]), repeat=digest(items[1]),
                  ticks=proof["ticks"], maximum=max(p["maximum"], q["maximum"]),
                  peak=max(p["peak"], q["peak"]), seconds=p["seconds"]+q["seconds"],
                  slower=max(p["seconds"], q["seconds"]), anchors=count,
                  calibration=proof["calibration"]["contacts"], code=r.stamp(proof["code"]),
                  proof=stamp(proof))
    return record, proof, sources, f["part"]["piece"]


def main(out, write):
    from collections import defaultdict
    run.ready(out)
    assert run.existing(out)[0] == 18
    assert list(run.fb.ARMS) == list(test.ARMS) and run.CHANNELS == test.CHANNELS
    parents, old = [r.rows(k, "footbridge") for k in ("fits", "choices")]
    records, items = [], []
    for i in test.SEEDS:
        trials = {}
        for a in test.ARMS:
            fit, = subset(parents, i, a)
            trials[a] = read(out, i, a, fit, subset(old, i, a))
        assert len({r.stamp(v[1]["letters"]) for v in trials.values()}) == 1
        assert len({v[3] for v in trials.values()}) == 1
        byarm = defaultdict(list)
        for j in range(270):
            for k, ch in enumerate(run.CHANNELS):
                refs = defaultdict(dict)
                for a in test.ARMS:
                    _, proof, sources, t = trials[a]
                    line = proof["records"][j]
                    v = line["outputs"][23*k:23*(k+1)]
                    byarm[a].append(answers(line, proof["letters"], i, a, ch, v, sources[j], refs, t))
        for a in test.ARMS:
            result = trials[a][0]
            result["release"] = r.stamp([[str(x) for x in entry.values()] for entry in byarm[a]])
            records.append(result)
            items.extend(byarm[a])
    assert len(records) == 9 and len(items) == 9720
    test.table("runs", records, 9, write)
    test.table("items", items, 810, write)
    print("BRIDGECODE", len(records), "endpoints and", len(items), "alphabet rows")


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[2:] in ([], ["--write"])
    main(Path(sys.argv[1]), len(sys.argv) == 3)
