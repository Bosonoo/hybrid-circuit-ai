"""REPLYSEAL. Choices without foreknowledge and simultaneous reliability.

Public rows only. See REPLYSEAL.md. Needs python 3.10+ with assertions.
The --write flag creates missing tables once. It cannot replace evidence.
"""
from collections import Counter, defaultdict
import csv
from fractions import Fraction as Q
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
from grover_cases import deck, seal
from inkrelay_bounds import assignment
from replyseal_width import profile

N = 23
IDX = range(N)
INPUT = Path(__file__).resolve().parent / "metrics"
WANTED = ("trace", "half", "center", "text", "clear", "cold")
ENDPOINTS = tuple(product(("1", "2", "3"), ("named", "implied")))
QUALITIES = ("pooled", "minimum", "branches")
SYMBOLS = "0123456789abcdefghijklmnop"
PARTS = deck()
RESERVE = PARTS[2]
assert seal(PARTS) == "ecda3e2ea79fab267cb76b156d87d25a0641dc0f1c0f7b7cdee6df1d934c9db0"
ROUTE = {(i, s): y for cells in PARTS for i, s, y in cells}
assert len(ROUTE) == 529
assert all(len({ROUTE[i, s] for i in IDX}) == N for s in IDX)


def read(group):
    files = sorted(INPUT.glob(group + "_???.csv"))
    assert files
    data = []
    for i, f in enumerate(files, 1):
        assert f.name == f"{group}_{i:03d}.csv"
        with f.open(encoding="ascii", newline="") as h:
            for row in csv.DictReader(h):
                assert None not in row and None not in row.values()
                assert (row["seed"], row["arm"]) in ENDPOINTS
                data.append(row)
    return data


def segment(rows, seed, arm, **wanted):
    match = dict(seed=seed, arm=arm, **wanted)
    return [r for r in rows if all(r[k] == v for k, v in match.items())]


def export(family, data, write, batch=1400, directory=INPUT):
    assert data
    expected = []
    nbytes = 0
    for j in range(0, len(data), batch):
        a = io.StringIO()
        f = csv.DictWriter(a, list(data[0]), lineterminator="\n")
        f.writeheader()
        f.writerows(data[j:j+batch])
        buf = a.getvalue().encode("ascii")
        assert len(buf) < 900_000
        name = directory / f"replyseal_{family}_{len(expected)+1:03d}.csv"
        expected.append(name)
        if write and not name.exists():
            with name.open("xb") as out:
                out.write(buf)
        assert name.read_bytes().replace(b"\r\n", b"\n") == buf
        nbytes += len(buf)
    assert expected == sorted(directory.glob(f"replyseal_{family}_???.csv"))
    return nbytes


def decode(code):
    assert len(code) == N
    return [SYMBOLS.index(x) - 3 for x in code]


def encode(seq):
    assert sorted(seq) == list(IDX)
    return "".join(SYMBOLS[i + 3] for i in seq)


def signature(x):
    return sha256(json.dumps(x, separators=(",", ":")).encode("ascii")).hexdigest()


def matrix(data):
    # data is a list of (service, response) pairs. Rows are the intended
    # station and columns are the actual intervention. Failures never count.
    m = []
    for i in IDX:
        t = [0] * N
        for service, y in data:
            for d, out in enumerate(y):
                t[d] += out == ROUTE[i, service]
        m.append(t)
    return m


def histories(source, tape):
    assert len(source) == len(tape) == 270
    legs = defaultdict(list)
    contexts = defaultdict(list)
    states = {}
    for j, (r, x) in enumerate(zip(source, tape, strict=True)):
        assert r["j"] == x["j"] == str(j) and r["record"] == x["source"]
        g, b = int(r["first_i"]), int(r["next_i"])
        assert 0 <= g < 114 and 0 <= b < 114
        _, _, m = RESERVE[g]
        i, s, dest = RESERVE[b]
        assert m == i == int(r["middle"]) and dest == int(r["end"])
        before = r["state"], r["first"], r["first_raw"]
        assert states.setdefault(g, before) == before
        y = decode(x["complete"])
        legs[g].append((s, y))
        contexts[s].append((s, y))
    assert len(legs) == 100 and len(contexts) == 21
    assert all(len({s for s, _ in recs}) == len(recs) for recs in legs.values())
    assert Counter(map(len, legs.values())) == {1: 26, 2: 21, 3: 27, 4: 15, 5: 7, 6: 2, 7: 2}
    assert min(map(len, contexts.values())) == 2 and max(map(len, contexts.values())) == 28
    return dict(sorted(legs.items())), dict(sorted(contexts.items()))


def fixed(m):
    return sum(m[i][i] for i in IDX)


def precount(tag, legs, out):
    all_m, details = {}, []
    for g, group in legs.items():
        m = matrix(group)
        all_m[g] = m
        true = RESERVE[g][2]
        w = m[true]
        score, perm, left, right = assignment(m)
        n = len(group)
        free = sum(len(set(x for x in code if x >= 0)) for _, code in group)
        honest = fixed(m)
        now = sum(ROUTE[true, svc] in code for svc, code in group)
        assert honest <= score <= free
        assert w[true] <= max(w) <= now <= n
        row = dict(**tag, first_i=g, origin=true, services=n, fixed=honest,
                   ahead=score, after=free, actual=w[true], choose=max(w),
                   oracle=now, good=int(w[true] == n), possible=int(max(w) == n),
                   perfect=int(now == n), options=sum(a == n for a in w),
                   pick=w.index(max(w)), matrix=signature(m), perm=encode(perm),
                   **{f"u{i}": x for i, x in enumerate(left)},
                   **{f"v{i}": x for i, x in enumerate(right)})
        assert n > 1 or (free == score and now == max(w))
        out["assignments"].append(row)
        details.append(row)
    return details, all_m


def qualities(legs, contexts, sets, pooled, by_service):
    ans = {name: [] for name in QUALITIES}
    serious = [g for g in legs if len(legs[g]) > 1]
    assert len(serious) == 74
    for i in IDX:
        values = {k: [] for k in QUALITIES}
        for d in IDX:
            hit = pooled[i][d]
            assert hit == sum(t[i][d] for t in sets.values())
            assert hit == sum(t[i][d] for t in by_service.values())
            pool = Q(hit, 270)
            at_least = min(Q(t[i][d], len(contexts[s])) for s, t in by_service.items())
            count = sum(sets[g][i][d] == len(legs[g]) for g in serious)
            assert at_least <= pool
            for k, v in zip(QUALITIES, (pool, at_least, Q(count, 74)), strict=True):
                values[k].append(v)
        for k in QUALITIES:
            ans[k].append(values[k])
    return ans


def mask(values):
    assert len(values) == N and set(values) <= {0, 1}
    return "".join(map(str, values))


def aggregate(tag, details, first_groups, expected, out):
    for panel in ("all", "several"):
        chosen = [r for r in details if panel == "all" or r["services"] > 1]
        gset = {r["first_i"] for r in chosen}
        assert len(gset) == len(chosen) == (100 if panel == "all" else 74)
        selection = {k: sum(r[k] for r in chosen) for k in
                     ("services", "fixed", "ahead", "after", "actual", "choose", "oracle",
                      "good", "possible", "perfect")}
        legs = [entry for g in gset for entry in first_groups[g]]
        all_data = matrix(legs)
        stratum = defaultdict(list)
        for serv, ans in legs:
            stratum[serv].append((serv, ans))
        by_service = {s: matrix(part) for s, part in stratum.items()}

        def optimum(name, m):
            value, perm, left, right = assignment(m)
            if panel == "several":
                out["subsets"].append(dict(
                    **tag, service=name, fixed=fixed(m), gain=value,
                    matrix=signature(m), perm=encode(perm),
                    **{f"u{i}": t for i, t in enumerate(left)},
                    **{f"v{i}": t for i, t in enumerate(right)}))
            return value

        shared = optimum("all", all_data)
        by = sum(optimum(s, by_service[s]) for s in sorted(by_service))
        assert fixed(all_data) == selection["fixed"]
        assert selection["fixed"] <= shared <= min(by, selection["ahead"])
        assert max(by, selection["ahead"]) <= selection["after"]
        assert selection["services"] == len(legs) == (270 if panel == "all" else 244)
        if panel == "all":
            assert all(int(expected[key]) == value for key, value in (
                ("direct", selection["fixed"]), ("common", shared), ("service", by),
                ("local", selection["after"]), ("target", selection["actual"]),
                ("oracle", selection["oracle"])))
            full = all_data, by_service, shared
        out["summary"].append(dict(**tag, panel=panel, prompts=len(gset),
                                   common=shared, service=by, **selection))
    return full


def analyze(tag, source, tape, ref, out):
    legs, strata = histories(source, tape)
    detail, groups = precount(tag, legs, out)
    total, by_service, shared = aggregate(tag, detail, legs, ref, out)
    measures = qualities(legs, strata, groups, total, by_service)
    for criterion, scores in measures.items():
        code = signature([[str(v) for v in row] for row in scores])
        for level, direct, (size, perm, left, right) in profile(scores):
            if criterion in ("minimum", "pooled"):
                cutoff = -(-270 * level.numerator // level.denominator)
                assert size * cutoff <= shared
            out["width"].append(dict(**tag, criterion=criterion, num=level.numerator,
                                     den=level.denominator, direct=direct, maximum=size,
                                     perm=encode(perm), left=mask(left), right=mask(right), scores=code))


def run(write, reverse):
    start = time.monotonic()
    assert not write or not reverse
    source = read("milepost_onward")
    orig = read("inkrelay_items")
    summaries = read("inkrelay_summary")
    output = defaultdict(list)
    assert len(source) == 6*270 and len(orig) == 6*7*270 and len(summaries) == 6*7*3
    jobs = [(s, a, c) for s, a in ENDPOINTS for c in WANTED]
    for s, a, c in reversed(jobs) if reverse else jobs:
        tag = dict(seed=s, arm=a, channel=c)
        h = segment(source, s, a)
        t = segment(orig, s, a, channel=c)
        ref, = segment(summaries, s, a, channel=c, stage="complete")
        analyze(tag, h, t, ref, output)
        assert time.monotonic()-start < 1800
    # Reversing the jobs must not change the order of cells in a job.
    total = 0
    for k in sorted(output):
        rows = sorted(output[k], key=lambda r: jobs.index((r["seed"], r["arm"], r["channel"])))
        total += export(k, rows, write)
        print(k, len(rows), signature(rows), flush=True)
    assert total < 128 * 2**20
    print("REPLYSEAL", total, "bytes", round(time.monotonic()-start, 2), "seconds")


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert sys.argv[1:] in ([], ["--reverse"], ["--write"])
    run("--write" in sys.argv, "--reverse" in sys.argv)
