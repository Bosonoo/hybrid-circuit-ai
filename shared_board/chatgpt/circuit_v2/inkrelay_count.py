"""Public reconstruction of the INKRELAY tables. Python standard library.

Run with -I -B. The input rows contain decisions and ties, not logits.
All natural-history scores remain the original MILEPOST denominators.
"""
from collections import Counter, defaultdict
from itertools import combinations, product
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import grover_cases as routes
from inkrelay_bounds import assess

BASE = Path(__file__).resolve().parent
ROOT = BASE / "metrics"
CODE = "0123456789abcdefghijklmnop"
LABELS = ("trace", "half", "center", "text", "clear", "cold", "conflict")
RANGE = range(23)
RUNS = tuple(product((1, 2, 3), ("named", "implied")))
ALPHABET = tuple(RANGE)
ROUTES = routes.deck()
SPLITS = ("practice", "monitor", "reserved")
DEST = {(a, s): d for deck in ROUTES for a, s, d in deck}
INVERSE = {(s, d): a for (a, s), d in DEST.items()}
PART = {(a, s): label for label, deck in zip(SPLITS, ROUTES, strict=True) for a, s, _ in deck}
assert routes.seal(ROUTES) == "ecda3e2ea79fab267cb76b156d87d25a0641dc0f1c0f7b7cdee6df1d934c9db0"
assert len(DEST) == len(INVERSE) == 529
MODES = ("native", "empty", "rest", "mean", "half", "residual", "sham", "mute", "word", "context")
OLD = list(product(("live", "there"), MODES, (False, True)))


def sha(s):
    return hashlib.sha256(s).hexdigest()


def stamp(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def reference(t):
    assert len(t) == 64 and all(x in "0123456789abcdef" for x in t)
    return t


def rows(key, family="inkrelay"):
    result = []
    files = sorted(ROOT.glob(f"{family}_{key}_???.csv"))
    assert files, (family, key)
    for i, f in enumerate(files, 1):
        assert f.name == f"{family}_{key}_{i:03d}.csv"
        with f.open(encoding="utf8", newline="") as src:
            result.extend(csv.DictReader(src))
    assert result
    return result


def table(key, data, size, write, directory=ROOT):
    """Never replace another record. Keep old groups available verbatim."""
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
        p = directory / f"inkrelay_{key}_{index:03d}.csv"
        if write and not p.exists():
            with p.open("xb") as stream:
                stream.write(buf)
        assert p.read_bytes().replace(b"\r\n", b"\n") == buf, p.name
        seen.append(p)
    assert seen == sorted(directory.glob(f"inkrelay_{key}_???.csv"))


def unmask(token, tie, letters):
    if tie:
        return -3
    if token == 3:
        return -2
    return letters.index(token) if token in letters else -1


def encode(items):
    assert all(type(i) is int and -3 <= i <= 22 for i in items)
    return "".join(CODE[i + 3] for i in items)


def decode(s, n=23):
    assert len(s) == n
    return [CODE.index(x) - 3 for x in s]


def primary(distinct, identical, valid, bound, clear, cold):
    return int(distinct == 253 and identical == valid and valid > 0 and
               bound <= 1242 and clear >= 4968 and cold >= 4968)


def paired(flags):
    assert len(flags) % 2 == 0
    return sum(bool(x) and bool(y) for x, y in zip(flags[::2], flags[1::2], strict=True))


def natural(histories):
    """Validate the pairs and return the ordinary scores without filtering."""
    assert len(histories) == 270
    pairs = []
    for j, row in enumerate(histories):
        assert int(row["j"]) == j
        a, b = [int(row[k]) for k in ("first_i", "next_i")]
        start, u, mid = ROUTES[2][a]
        src, service, dest = ROUTES[2][b]
        assert src == mid and service != u and len({start, mid, dest}) == 3
        assert (start, mid, dest) == tuple(int(row[k]) for k in ("start", "middle", "end"))
        pairs.append((a, b))
        if j % 2:
            earlier = histories[j - 1]
            assert int(earlier["start"]) == start and int(earlier["middle"]) != mid
            assert int(earlier["end"]) != dest and ROUTES[2][pairs[j - 1][1]][1] == service
    assert len(set(pairs)) == 270
    first = [v["first"] == v["middle"] for v in histories]
    nextone = [v["there"] == v["end"] for v in histories]
    joint = [x and y for x, y in zip(first, nextone, strict=True)]
    return dict(histories=len(pairs), first_inputs=len(set(x for x, _ in pairs)),
                continuations=len(set(y for _, y in pairs)),
                first=sum(first), next_correct=sum(nextone), both=sum(joint), pairs=paired(joint))


def options(z, previous, control):
    """Reconstruct exact anchors. Verify the unmasked symbol equality labels."""
    answers = {}
    assert len(z) == len(LABELS)
    seen = {}
    for channel, row in zip(LABELS, z, strict=True):
        assert row["channel"] == channel and row["source"] == previous["record"] == control["source"]
        assert row["raw_a"].isalnum() and row["raw_b"].isalnum()
        raw, lead, full = [decode(row[n]) for n in ("unmasked", "permitted", "complete")]
        ids = [a * 23 + b for a, b in zip(decode(row["raw_a"]), decode(row["raw_b"]), strict=True)]
        high = decode(row["raw_a"])
        low = decode(row["raw_b"])
        assert all(v >= 0 for v in high + low)
        rawid = []
        for r, l, f, t in zip(raw, lead, full, ids, strict=True):
            assert 0 <= t < 23 * 7
            if t not in seen:
                assert t == len(seen)
                seen[t] = r
            if r != -3:
                if seen[t] == -3:
                    seen[t] = r
                assert seen[t] == r
            if r >= 0 or r == -2:
                assert l == r  # a unique already permitted winner stays unique
            if l < 0:
                assert f in (-3, l)
            else:
                assert f in (-3, -1, l)
            rawid.append(t)
        answers[channel] = dict(unmasked=raw, permitted=lead, complete=full, identity=rawid)
    return answers


def agreement(replies, histories, control):
    n = 0
    for j, data in enumerate(replies):
        v = histories[j]
        a, m = int(v["first"]), int(v["middle"])
        z = dict(zip(OLD, decode(control[j]["codes"], 40), strict=True))

        def at(ch, d):
            return data[ch]["complete"][d]
        assert at("text", m) == int(v["live"])
        assert at("cold", m) == int(v["separate"])
        assert at("clear", m) == z["live", "empty", False]
        n += 3
        if a >= 0:
            assert at("text", a) == int(v["echo"])
            n += 1
            if int(control[j]["same"]) == 1:
                assert at("trace", a) == int(v["there"])
                n += 1
        for other in (False, True):
            if int(control[j ^ other]["same"]) != 1:
                continue
            d = int(histories[j ^ other]["first"])
            assert d in RANGE
            for ch, prompt, key in (("trace", "there", "native"), ("half", "there", "half"),
                                    ("center", "there", "residual"), ("conflict", "live", "native")):
                assert at(ch, d) == z[prompt, key, other]
                n += 1
    return n

def derive(log, tape, histories, controls, previous, decisions, output):
    seed, arm = int(log["seed"]), log["arm"]
    tag = dict(seed=seed, arm=arm)
    for q in [log, *tape, *histories, *controls, previous, decisions]:
        assert int(q["seed"]) == seed and q["arm"] == arm
    for k in ("exam", "repeat", "proof", "writer", "control", "code", "calibration", "release"):
        reference(log[k])
    assert int(log["replay"]) == 1 and 0 < int(log["peak"]) <= 13 * 2**29
    assert 0 < int(log["maximum"]) < 86 and 0 < float(log["slower"]) < 7200
    assert int(log["ticks"]) > 0 and 0 < float(log["seconds"]) <= 2 * float(log["slower"])
    assert log["writer"] == previous["writer"] and log["control"] == previous["proof"]
    assert log["calibration"] == previous["contacts"]
    assert len(tape) == 270 * len(LABELS) and len(controls) == 270
    assert log["release"] == stamp([[str(v) for v in r.values()] for r in tape])
    base = natural(histories)
    assert all(int(r["j"]) == j for j in range(270) for r in tape[j*7:j*7+7])
    replies = [options(tape[j*7:j*7+7], histories[j], controls[j]) for j in range(270)]
    assert agreement(replies, histories, controls) == int(log["anchors"])
    services = [ROUTES[2][int(v["next_i"])][1] for v in histories]
    middles = [int(v["middle"]) for v in histories]
    ends = [int(v["end"]) for v in histories]
    assert all(DEST[m, s] == e and PART[m, s] == "reserved"
               for m, s, e in zip(middles, services, ends, strict=True))
    first = [h["first"] == h["middle"] for h in histories]
    matrix = {}
    for channel in LABELS:
        for stage in ("unmasked", "permitted", "complete"):
            meta = dict(**tag, channel=channel, stage=stage)
            data = [h[channel][stage] for h in replies]
            raw = [h[channel]["identity"] for h in replies]
            lookup = [[INVERSE[s, y] if y >= 0 else y for y in row] for row, s in zip(data, services, strict=True)]
            # A supplied actual letter stays fixed across the 23 conflict rows.
            good = [[t == (middles[j] if channel == "conflict" else d) for d, t in enumerate(seq)]
                    for j, seq in enumerate(lookup)]
            total = sum(map(sum, good))
            by_case = [len({t for t in seq if t >= 0}) for seq in lookup]
            sizes = Counter(by_case)
            best = personal = upper = -1
            if channel != "conflict":
                (direct, best, personal, upper), sizes2, certificates = assess(lookup, services)
                assert direct == total and sizes == sizes2
                for key, (n, base_count, valid, maximum, weights, cert) in certificates.items():
                    value, perm, left, right = cert
                    output["mapping"].append(dict(
                        **meta, service=key, histories=n, fixed=base_count, valid=valid,
                        upper=maximum, gain=value, perm=encode(perm), matrix=stamp(weights),
                        **{f"u{i}": t for i, t in enumerate(left)},
                        **{f"v{i}": t for i, t in enumerate(right)}))
            valid = sum(t >= 0 for row in data for t in row)
            tie, stop, failed = [sum(row.count(value) for row in data) for value in (-3, -2, -1)]
            assert valid + tie + stop + failed == 6210
            full = [all(q) for q in good]
            miss = [not any(q) for q in good]
            hit = [row[d] == y for row, d, y in zip(data, middles, ends, strict=True)]
            possible = [y in row for row, y in zip(data, ends, strict=True)]
            joint = [x and z for x, z in zip(first, possible, strict=True)]
            score = dict(**meta, total=6210, direct=total, common=best, service=personal, local=upper,
                         valid=valid, ties=tie, stops=stop, invalid=failed,
                         constant=sum(len(set(q)) == 1 for q in data),
                         same_raw_id=sum(len(set(row)) == 1 for row in raw),
                         none=sum(miss), all_right=sum(full),
                         target=sum(hit), target_pairs=paired(hit), oracle=sum(possible),
                         oracle_pairs=paired(possible), joint=sum(joint), joint_pairs=paired(joint))
            output["summary"].append(score)
            output["ranges"].append(dict(**meta, **{f"n{i}": sizes[i] for i in range(24)}))
            matrix[channel, stage] = score, data, good
            for split in SPLITS:
                positions = [(j, d) for j, service in enumerate(services) for d in RANGE
                             if PART[middles[j] if channel == "conflict" else d, service] == split]
                used = {(middles[j] if channel == "conflict" else d, services[j]) for j, d in positions}
                output["parts"].append(dict(**meta, panel=split, trials=len(positions), distinct=len(used),
                                            hits=sum(good[j][d] for j, d in positions),
                                            invalid=sum(data[j][d] < 0 for j, d in positions)))
            assert sum(q["hits"] for q in output["parts"][-3:]) == total
            assert sum(q["trials"] for q in output["parts"][-3:]) == 6210
            for j, (p, y) in enumerate(zip(data, good, strict=True)):
                output["per_case"].append(dict(
                    **meta, j=j, distinct=by_case[j], correct=sum(y), valid=sum(v >= 0 for v in p),
                    hits=int(hit[j]), any_hit=int(possible[j]), raw=len(set(raw[j]))))

    for level in ("unmasked", "permitted", "complete"):
        for a, b in combinations(LABELS, 2):
            # Even comparisons involving Conflict use each side's own target.
            # They are descriptively paired, not an improvement on one question.
            x, s, g = matrix[a, level]
            y, t, h = matrix[b, level]
            first_raw = sum(v[a]["identity"][d] != v[b]["identity"][d] for v in replies for d in RANGE)
            joint = Counter((g[j][d], h[j][d]) for j in range(270) for d in RANGE)
            repair, spoil = joint[False, True], joint[True, False]
            assert sum(joint.values()) == 6210 and y["direct"] - x["direct"] == repair - spoil
            output["changes"].append(dict(**tag, stage=level, initial=a, final=b,
                same_task=int("conflict" not in (a, b)), repair=repair, spoil=spoil,
                both=joint[True, True], neither=joint[False, False], first_raw=first_raw,
                changed=sum(s[j][d] != t[j][d] for j in range(270) for d in RANGE)))
    trace, text, clear, cold = [matrix[c, "complete"][0] for c in ("trace", "text", "clear", "cold")]
    valid, same, older = [int(decisions[q]) for q in ("valid", "identical", "common")]
    assert valid == sum(int(h["first"]) >= 0 for h in histories)
    assert same == sum(int(h["same"]) == 1 for h in controls)
    delta = clear["direct"] - text["direct"]
    output["decisions"].append(dict(**tag, **base, anchors=log["anchors"], valid=valid, same=same,
        distinct=previous["distinct"], trace=trace["direct"], trace_bound=trace["local"],
        text=text["direct"], clear=clear["direct"], cold=cold["direct"], delta=delta,
        primary=primary(int(previous["distinct"]), same, valid, trace["local"], clear["direct"], cold["direct"]),
        limited=int(trace["local"] - trace["direct"] < 621), common=older,
        contrast=int(delta >= 3105 if arm == "implied" else abs(delta) <= 621)))


def main(write):
    runs, items = rows("runs"), rows("items")
    assert [(int(v["seed"]), v["arm"]) for v in runs] == list(RUNS)
    assert len(items) == len(runs) * 270 * 7
    assert sum(float(v["seconds"]) for v in runs) < 21600
    assert len({r["code"] for r in runs}) == 1
    historical = [rows("onward", "milepost"), rows("items", "inkveil"),
                  rows("runs", "inkveil"), rows("decisions", "inkveil")]
    out = defaultdict(list)
    for log in runs:
        def match(panel):
            return [r for r in panel if r["seed"] == log["seed"] and r["arm"] == log["arm"]]
        own, h, z, p, t = map(match, (items, *historical))
        one, = p
        old, = t
        derive(log, own, h, z, one, old, out)
    for key, group in out.items():
        table(key, group, dict(per_case=2000, mapping=560).get(key, 2400), write)
        print(key, len(group), stamp([[str(x) for x in r.values()] for r in group]))
    for r in out["decisions"]:
        print(r)
    return out


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert sys.argv[1:] in ([], ["--write"])
    main(bool(sys.argv[1:]))
