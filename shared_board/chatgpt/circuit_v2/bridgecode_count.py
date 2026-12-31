"""BRIDGECODE public scoring. Standard library only."""
from collections import Counter, defaultdict
import argparse
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkrelay_count as r
import bridgecode_identify as stats

ARMS = ("mapped", "rotated", "average")
SEEDS = (1, 2, 3)
CHANNELS = ("there", "take", "text", "conflict")
STAGES = ("unmasked", "permitted", "complete")
R = range(23)
FAMILY = "bridgecode"
RESERVE = r.ROUTES[2]


def export(tables, write):
    for name, values in tables.items():
        table(name, values, 900, write)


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
        p = directory / f"bridgecode_{key}_{index:03d}.csv"
        if write and not p.exists():
            with p.open("xb") as stream:
                stream.write(buf)
        assert p.read_bytes().replace(b"\r\n", b"\n") == buf, p.name
        seen.append(p)
    assert seen == sorted(directory.glob(f"inkrelay_{key}_???.csv"))


def subset(data, i, a):
    return [q for q in data if int(q["seed"]) == i and q["arm"] == a]


def linked(earlier, packed, run, i, a):
    logs = [[str(x) for x in z.values()] for z in packed]
    assert run["release"] == r.stamp(logs)
    assert len(earlier) == 270 and len(packed) == 1080
    assert int(run["replay"]) == 1 and 0 < float(run["slower"]) < 7200
    assert float(run["maximum"]) < 86 and int(run["peak"]) <= 13*2**29
    assert int(run["ticks"]) > 0
    for k in ("original", "control", "exam", "repeat", "calibration", "code", "proof", "writer"):
        r.reference(run[k])
    groups = defaultdict(list)
    count = 0
    for j, old in enumerate(earlier):
        assert int(old["seed"]) == i and old["arm"] == a and int(old["j"]) == j
        first = int(old["first"])
        other = int(earlier[j ^ 1]["first"])
        origin = int(old["middle"])
        l, n = int(old["a"]), int(old["b"])
        assert RESERVE[l][2] == origin == RESERVE[n][0]
        assert RESERVE[n][2] == int(old["end"])
        for pos, channel in enumerate(CHANNELS):
            entry = packed[4*j+pos]
            assert (entry["channel"], int(entry["j"])) == (channel, j)
            assert r.reference(entry["source"]) == old["record"]
            assert entry["state"] == r.reference(old["saved"])
            k = int(entry["same"])
            assert (k in (0, 1)) if first in R else k == -1
            if not pos:
                count += int(first in R) + 1 + 3*(k == 1)
                other_same = int(packed[4*(j ^ 1)]["same"]) == 1
                count += 2*other_same
            assert k == int(packed[4*j]["same"])
            values = {name: r.decode(entry[name]) for name in STAGES}
            actual = values["complete"]
            for name, code in values.items():
                assert len(code) == 23 and all(t in range(-3, 23) for t in code)
            for y, z in zip(values["permitted"], actual, strict=True):
                if z in R:
                    assert y == z
            if channel == "text":
                assert actual[origin] == int(old["live"])
            elif channel == "conflict" and k == 1:
                assert actual[first] == int(old["live"])
            elif channel in ("there", "take"):
                if k == 1:
                    assert actual[first] == int(old[channel])
                if other_same:
                    assert actual[other] == int(old["swap"+str(pos)])
            groups[channel].append(entry)
    assert count == int(run["anchors"])
    return groups


def numbers(seq):
    return ".".join(map(str, seq))


def publish_certificate(d, proof):
    size, perm, left, right = proof
    return dict(**d, best=size, perm=r.encode(perm), left=numbers(left), right=numbers(right))


def results(info, data, query, output):
    # The supervised rotation applies only to 'there'. On the remaining
    # channels its score is a control for indiscriminate comparisons.
    arm = info["arm"]
    planted = stats.ROT if arm == "rotated" else stats.ID
    m = stats.matrix(data, stats.part_table("practice"))
    top, rivals, gap = stats.identify(m)
    optimum = top[1]
    split = stats.split(data, optimum, planted)
    counts, sizes, cert = stats.sums(data)
    direct, best, byservice, local = counts
    allmat = stats.matrix(data, r.DEST)
    assert allmat == cert["all"][4]
    assert top[0] == split["practice"]["selected"]
    assert direct == sum(t["direct"] for t in split.values())
    assert sum(t["total"] for t in split.values()) == 6210
    selected = stats.value(allmat, optimum)
    given = stats.value(allmat, planted)
    assert max(selected, given) <= best
    same = sum(a == b for a, b in zip(planted, optimum, strict=True))
    z = dict(**info, total=6210, direct=direct, best=best, services=byservice,
             local=local, given=given, selected=selected, recovered=same,
             gap=gap, missing=6210-cert["all"][2], one=sizes[1], full=sizes[23],
             reserved_given=split["reserved"]["planted"], reserved_total=split["reserved"]["total"])
    z["pass_check"] = int(stats.cut(z)) if info["stage"] == "complete" else -1
    output["summary"].append(z)
    for part, sub in split.items():
        output["partitions"].append(dict(**info, part=part, **sub))
    for tag in sorted(cert, key=str):
        output["maxima"].append(publish_certificate(dict(**info, label=tag), cert[tag][-1]))
    output["practice"].append(publish_certificate(dict(**info, avoid=-1), top))
    for j, rival in enumerate(rivals):
        output["practice"].append(publish_certificate(dict(**info, avoid=j), rival))
    if info["stage"] == "complete":
        for name, (identity, prescribed, width) in stats.widths(data, query, planted).items():
            assert name != "pooled" or 216*width[0] <= best
            output["widths"].append(publish_certificate(
                dict(**info, condition=name, direct=identity, given=prescribed), width))
    return z


def similarity(groups, i, out):
    """Compare the three proposals at the same history, channel and intervention."""
    for channel in CHANNELS:
        counters = Counter()
        for j in range(270):
            items = [groups[a][channel][j] for a in ARMS]
            assert len({x["state"] for x in items}) == 1
            for d in R:
                trigger = {int(v["trigger"][d]) for v in items}
                assert trigger <= {0, 1}
                for band, mode in zip(("raw_id", "allowed_id", "tape_id"), STAGES, strict=True):
                    index = [int(v[band][d]) for v in items]
                    assert index[0] == 0 and set(index) == set(range(1 + max(index)))
                    assert 0 <= index[1] <= 1 and 0 <= index[2] <= max(index[:2]) + 1
                    score = [x[mode][d] for x in items]
                    for j1 in range(3):
                        for j2 in range(j1):
                            if index[j1] == index[j2]:
                                assert score[j1] == score[j2]
                    counters[band] += int(len(set(index)) == 1)
                    if band == "tape_id":
                        counters["diff_with"] += int(max(index) != 0 and 1 in trigger)
                        counters["diff_without"] += int(max(index) != 0 and 1 not in trigger)
                counters["trigger_any"] += int(1 in trigger)
        assert counters["tape_id"] + counters["diff_without"] + counters["diff_with"] == 6210
        out["equality"].append(dict(seed=i, channel=channel, tested=6210, **counters))


def analyze(i, logs, earlier, packed, reverse, output):
    groups = {}
    gate = {}
    for arm in ARMS:
        fit, = subset(logs, i, arm)
        prev = subset(earlier, i, arm)
        group = linked(prev, subset(packed, i, arm), fit, i, arm)
        groups[arm] = group
        order = list(range(270))[::-1 if reverse else 1]
        query = [int(prev[j]["a"]) for j in order]
        for channel in CHANNELS:
            for stage in STAGES:
                fields = dict(seed=i, arm=arm, channel=channel, stage=stage)
                seq = [(RESERVE[int(prev[j]["b"])][1], r.decode(group[channel][j][stage])) for j in order]
                if channel == "conflict":
                    match = [[y == int(prev[j]["end"]) for y in values]
                             for j, (_, values) in zip(order, seq, strict=True)]
                    same = [len(set(v)) == 1 for _, v in seq]
                    output["conflict"].append(dict(**fields, hits=sum(map(sum, match)),
                        always=sum(map(all, match)), never=sum(not any(m) for m in match),
                        unchanged=sum(same), constant_wrong=sum(s and not any(z)
                            for s, z in zip(same, match, strict=True))))
                    continue
                row = results(fields, seq, query, output)
                if stage == "complete":
                    gate[arm, channel] = row["pass_check"]
    similarity(groups, i, output)
    positive = all(gate[a, "there"] for a in ARMS)
    transfer = all(gate[a, k] for a in ARMS for k in ("text", "take"))
    check = all(x["raw_id"] == x["allowed_id"] == 6210 for x in output["equality"]
                if x["seed"] == i and x["channel"] != "there")
    output["decision"].append(dict(seed=i, recovered=int(positive), specific=int(transfer),
                                   unchanged_first=int(check)))


def main(reverse, write):
    begin = time.monotonic()
    logs, packed = [r.rows(name, FAMILY) for name in ("runs", "items")]
    earlier, previous = [r.rows(name, "footbridge") for name in ("choices", "fits")]
    assert len(logs) == len(previous) == 9 and len(earlier) == 2430 and len(packed) == 9720
    for log in logs:
        ref, = subset(previous, int(log["seed"]), log["arm"])
        assert ref["writer"] == log["writer"] and ref["proof"] == log["control"]
    output = defaultdict(list)
    for i in SEEDS:
        analyze(i, logs, earlier, packed, reverse, output)
    export(output, write)
    print("BRIDGECODE", output["decision"], round(time.monotonic() - begin, 2))


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    assert not (args.reverse and args.write)
    main(args.reverse, args.write)
