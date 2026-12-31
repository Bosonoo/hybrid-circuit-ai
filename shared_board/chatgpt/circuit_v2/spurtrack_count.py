"""Public SPURTRACK scoring using only categorical choices and the 23-station table.
The stronger ancestor-specific audit of the old gates is in spurtrack_history.py.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkrelay_count as r
import writeback_cases as c

FAMILY = "spurtrack"
NAMES = ("first", "there", "take", "live", "redirect")
METHODS = ("actual", "raw")
SEEDS = (1, 2, 3)
ARMS = ("agree", "vary")
MAIN = c.exams()["onward"]
assert len(MAIN) == 270 and r.ROUTES[2] == c.HELD


def table(key, data, size, write):
    """Never replace another record. Keep old groups available verbatim."""
    import io, csv
    directory = r.ROOT
    assert data
    seen = []
    for index, position in enumerate(range(0, len(data), size), 1):
        chunk = data[position:position + size]
        out = io.StringIO()
        author = csv.DictWriter(out, list(data[0]), lineterminator="\n")
        author.writeheader()
        for x in chunk:
            assert set(x) == set(data[0])
            author.writerow(x)
        buf = out.getvalue().encode("ascii")
        assert len(buf) < 900_000
        p = directory / f"{FAMILY}_{key}_{index:03d}.csv"
        if write and not p.exists():
            with p.open("xb") as stream:
                stream.write(buf)
        assert p.read_bytes().replace(b"\r\n", b"\n") == buf, p.name
        seen.append(p)
    assert seen == sorted(directory.glob(f"{FAMILY}_{key}_???.csv"))


def subset(data, i, a):
    return [q for q in data if int(q["seed"]) == i and q["arm"] == a]


def details(trial, answer, tag, j):
    """Return all stopped answers. Cross-check the earlier public score and the mate's origin."""
    assert int(trial["j"]) == int(answer["j"]) == j
    assert r.reference(trial["record"]) == answer["record"] and trial["state"] == answer["state"]
    a, b = MAIN[j]
    first, second, mate = c.HELD[a], c.HELD[b], c.HELD[MAIN[j ^ 1][1]]
    assert first[2] == second[0] != mate[0] and second[1] == mate[1] and second[2] != mate[2]
    assert tuple(int(answer[n]) for n in ("first_i", "next_i", "start", "middle", "end")) == (
        a, b, first[0], first[2], second[2])
    target = dict(first=first[2], there=second[2], take=second[2], live=second[2], redirect=mate[2])
    for mode in METHODS:
        values = {k: int(trial[mode+"_"+k]) for k in NAMES}
        assert all(y in range(-3, 23) for y in values.values())
        if mode == "actual":
            assert all(values[k] == int(answer[k]) for k in NAMES[:-1])
        def hit(k):
            return int(values[k] == target[k])
        flags = {k: hit(k) for k in NAMES}
        for k in ("there", "take"):
            flags["with_"+k] = hit("first")*hit(k)
            flags["all_"+k] = hit("first")*hit(k)*hit("live")*hit("redirect")
        flags["all_forms"] = int(all(hit(k) for k in NAMES))
        flags["name_pair"] = hit("first")*hit("live")
        flags["common"] = int(values["live"] == values["redirect"] >= 0)
        flags["unchanged"] = int(values["live"] == values["redirect"])
        flags["old_destination"] = int(values["redirect"] == second[2])
        flags["switched_early"] = int(values["live"] == mate[2])
        flags["wrong_turn"] = int(values["there"] == mate[2])
        flags["wrong_other"] = int(values["take"] == mate[2])
        yield dict(**tag, mode=mode, j=j, **flags), values


def compare(u, v):
    assert len(u) == len(v) and all(x in (0, 1) for x in u+v)
    n = Counter(zip(u, v, strict=True))
    return dict(n=len(v), before=sum(u), after=sum(v), gain=sum(v)-sum(u),
                both=n[1, 1], repairs=n[0, 1], spoils=n[1, 0], neither=n[0, 0])


def aggregate(pair, u, v):
    if pair:
        assert len(u) == len(v) == 270
        u, v = ([a*b for a, b in zip(t[::2], t[1::2], strict=True)] for t in (u, v))
    return compare(u, v)


def safe_sets(t, i, a):
    """Pair old successes by case. All booleans have good=1, including quiet."""
    out = defaultdict(dict)
    def put(k, key, bit):
        assert key not in out[k] and int(bit) in (0, 1)
        out[k][key] = int(bit)
    def get(n):
        return subset(t[n], i, a)
    writer, = get("writers")
    visits = get("ordinary")
    for row in visits:
        key = r.reference(row["card"])
        bits, silent = row["exact"], row["quiet"]
        assert len(bits) == len(silent) > 0 and set(bits+silent) <= {"0", "1"}
        put("ordinary", key, "0" not in bits)
        for j, v in enumerate(silent):
            if v == "1":
                put("user_wait", (key, j), bits[j])
    assert sum(out["ordinary"].values()) == int(writer["visit_complete"])
    assert len(out["user_wait"])-sum(out["user_wait"].values()) == int(writer["visit_unwanted"])
    assert len(visits) == 192 and sum(len(row["exact"]) for row in visits) == int(writer["visit_attempts"])
    for row in get("visits"):
        if row["lead"] == "self":
            key = tuple(str(row[k]) for k in ("format", "part", "j", "service", "flip", "index"))
            put("worker", key, row["success"])
            put("worker_wait", key, row["wait"])
    for row in get("items"):
        key = tuple(str(row[k]) for k in ("j", "swap"))
        put("story", key, row["both"])
        put("story_wait", key, 1-int(row["unsolicited"]))
    for row in get("fresh"):
        put("report_wait", (row["form"], int(row["j"])), row["quiet"])
    for row in get("onward"):
        put("interrupt", int(row["j"]), int(row["inter"]) == 0)
    assert len(out["worker"]) == 192 and len(out["story"]) == 24
    assert len(out["report_wait"]) == 234 and len(out["interrupt"]) == 270
    return out


def gate(stats, tr, retention):
    """Apply all criteria separately within each seed."""
    ok = lambda k: 20*stats[k]["both"] >= 19*stats[k]["before"]
    keep = int(all(ok(k) for k in ("there_pair", "live_pair", "first_history")))
    main = stats["all_there_pair"]
    primary = int(main["after"] >= 108 and main["gain"] >= 27 and keep)
    second = int(stats["all_take_pair"]["after"] >= 108)
    prior = int(all(int(tr[k]) for k in ("qualified", "rule_preserved", "conversational",
                "followup", "report", "transfer", "earlier", "writing")))
    safe = int(all(record["spoils"] == 0 for record in retention))
    return dict(before=main["before"], after=main["after"], gain=main["gain"],
                repairs=main["repairs"], spoils=main["spoils"], retained=keep,
                primary=primary, wording=second, earlier=prior, protected=safe,
                combined=primary*second*prior*safe)


def study(t, reverse=False):
    result = defaultdict(list)
    assert len(t["branches"]) == len(t["onward"]) == 6*270
    assert len(t["runs"]) == len(t["cost"]) == len(t["transfer"]) == 6
    for i in (SEEDS[::-1] if reverse else SEEDS):
        both = [subset(t["runs"], i, a)[0] for a in ARMS]
        assert both[0]["parent"] == both[1]["parent"] and both[0]["whole"] != both[1]["whole"]
        sorted_cases = {}
        protection = {}
        for arm in ARMS:
            tag = dict(seed=i, arm=arm)
            qs, old, proof = [subset(t[k], i, arm) for k in ("branches", "onward", "cost")]
            assert len(qs) == len(old) == 270 and len(proof) == 1
            assert proof[0]["outcomes"] == r.stamp([[str(v) for v in row.values()] for row in qs])
            assert float(proof[0]["running"]) < 28800
            assert int(proof[0]["size"]) <= 2*2**30 and float(proof[0]["fit"]) < 3600
            assert max(float(proof[0][k]) for k in ("exam", "repeat")) < 7200
            choices = defaultdict(list)
            errors = defaultdict(Counter)
            for j in (reversed(range(270)) if reverse else range(270)):
                for row, values in details(qs[j], old[j], tag, j):
                    choices[row["mode"]].append(row)
                    result["success"].append(row)
                    for k, val in values.items():
                        errors[row["mode"], k][val] += 1
            for mode in METHODS:
                sorted_cases[arm, mode] = sorted(choices[mode], key=lambda x: x["j"])
                for k in NAMES:
                    bins = errors[mode, k]
                    count = sum(z[k] for z in choices[mode])
                    valid = sum(bins[v] for v in range(23))
                    result["answers"].append(dict(**tag, mode=mode, branch=k, correct=count,
                        wrong=valid-count, tie=bins[-3], premature=bins[-2], invalid=bins[-1]))
            protection[arm] = safe_sets(t, i, arm)
        old_rows = []
        for k, fields in protection["agree"].items():
            after = protection["vary"][k]
            assert set(fields) == set(after)
            line = dict(seed=i, family=k, **compare(list(fields.values()), [after[n] for n in fields]))
            result["retention"].append(line)
            old_rows.append(line)
        for mode in METHODS:
            before, after = [sorted_cases[arm, mode] for arm in ARMS]
            stats = {}
            for k in sorted(set(before[0])-{"j", "mode", "seed", "arm"}):
                for unit in ("pair", "history"):
                    data = aggregate(unit == "pair", [v[k] for v in before], [v[k] for v in after])
                    stats[k+"_"+unit] = data
                    result["paired"].append(dict(seed=i, mode=mode, field=k, unit=unit, **data))
            tr, = subset(t["transfer"], i, "vary")
            result["decisions"].append(dict(seed=i, mode=mode, **gate(stats, tr, old_rows)))
    for k, rows in result.items():
        rows.sort(key=lambda row: tuple(row.get(n, "") for n in
                  ("seed", "arm", "mode", "j", "branch", "family", "field", "unit")))
    return result


def run(write, reverse):
    data = {k: r.rows(k, FAMILY) for k in ("runs", "branches", "onward", "cost", "transfer",
                                           "ordinary", "visits", "writers", "items", "fresh")}
    out = study(data, reverse)
    for k, rows in out.items():
        table(k, rows, 540, write)
    print("SPURTRACK public", [v for v in out["decisions"] if v["mode"] == "actual"])


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--write", action="store_true")
    args.add_argument("--reverse", action="store_true")
    opts = args.parse_args()
    assert not (opts.write and opts.reverse)
    run(opts.write, opts.reverse)
