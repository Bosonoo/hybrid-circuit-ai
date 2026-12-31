"""Independent certificate audit for INKRELAY and REPLYSEAL.

Execute from any directory with Python -I -B and assertions on. No other
project module, model file, tensor library or optimizer is imported.
Recreates the three-way assignment strata and the new timing strata from
public codes. Does not authenticate any private network or infer logits.
"""
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent / "metrics"
R = range(23)
N = range(270)
STAGES = ("unmasked", "permitted", "complete")
QUESTIONS = ("trace", "half", "center", "text", "clear", "cold")
CODE = {c: i-3 for i, c in enumerate("0123456789abcdefghijklmnop")}
LEVELS = {F(0), F(1, 2), F(4, 5), F(9, 10), F(19, 20), F(1)}
SEEDS = tuple(itertools.product("123", ("named", "implied")))


def digest(a):
    return hashlib.sha256(json.dumps(a, separators=(",", ":")).encode("ascii")).hexdigest()


def generate():
    x = random.Random(6651092)
    seat = x.sample(R, 23)
    step = x.sample(R, 23)
    f = [[seat[(seat.index(i) + d) % 23] for i in R] for d in step]
    sequence = [(i, s, f[s][i]) for i in seat for s in R]
    x.shuffle(sequence)
    assert digest([sequence[:300], sequence[300:415], sequence[415:]]) == (
        "ecda3e2ea79fab267cb76b156d87d25a0641dc0f1c0f7b7cdee6df1d934c9db0")
    held = sequence[415:]
    pairs = []
    for x0 in R:
        for s in R:
            options = [(i, j) for i, (a, u, z) in enumerate(held) if a == x0 and u != s
                       for j, (y, v, b) in enumerate(held)
                       if y == z and v == s and len({a, y, b}) == 3]
            pairs.extend(options[:2*(len(options)//2)])
    assert len(pairs) == len(set(pairs)) == 270
    return held, f, pairs


HELD, ROW, PAIRS = generate()
FIRST = [a for a, b in PAIRS]
SERVE = [HELD[b][1] for a, b in PAIRS]
ORIGIN = [HELD[a][2] for a, b in PAIRS]
GOAL = [HELD[b][2] for a, b in PAIRS]
ONE = {u: [j for j in N if FIRST[j] == u] for u in sorted(set(FIRST))}
TWO = {v: [j for j in N if SERVE[j] == v] for v in sorted(set(SERVE))}
BRANCH = [g for g, jobs in ONE.items() if len(jobs) > 1]
assert (len(ONE), len(TWO), len(BRANCH)) == (100, 21, 74)


def load(prefix):
    rows = defaultdict(list)
    names = sorted(ROOT.glob(prefix + "_???.csv"))
    for index, name in enumerate(names, 1):
        assert name.name == f"{prefix}_{index:03d}.csv"
        with name.open(encoding="utf8", newline="") as h:
            for r in csv.DictReader(h):
                key = (r["seed"], r["arm"])
                assert None not in r and None not in r.values()
                rows[key].append(r)
    assert set(rows) == set(SEEDS)
    return rows


def index(records, *columns):
    out = {tuple(row[k] for k in columns): row for row in records}
    assert len(out) == len(records)
    return out


def decode(encoded, permutation=False):
    assert len(encoded) == 23
    v = [CODE[k] for k in encoded]
    if permutation:
        assert sorted(v) == list(R)
    return v


def to_origins(items, stage):
    return [[ROW[SERVE[j]].index(v) if v >= 0 else v for v in decode(row[stage])]
            for j, row in enumerate(items)]


def costs(outcomes, cases):
    mat = [[0]*23 for _ in R]
    for j in cases:
        for d, hit in enumerate(outcomes[j]):
            if hit >= 0:
                mat[hit][d] += 1
    return mat


def equals(r, **numbers):
    for k, value in numbers.items():
        assert int(r[k]) == value, (k, r[k], value)


def assignment(record, weights, key):
    """Check all 529 dual inequalities and a permutation attaining their sum."""
    assert record["matrix"] == digest(weights)
    perm = decode(record["perm"], True)
    primal = sum(weights[i][perm[i]] for i in R)
    u = [int(record["u" + str(i)]) for i in R]
    v = [int(record["v" + str(d)]) for d in R]
    assert all(u[i] + v[d] >= weights[i][d] for i in R for d in R)
    assert sum(u + v) == primal == int(record[key])
    assert sum(weights[i][i] for i in R) == int(record["fixed"])
    return primal


def cover(record, scores, q):
    """Any qualifying edge meets the cover. The stored assignment attains its size."""
    assert record["scores"] == digest([[str(x) for x in row] for row in scores])
    p = decode(record["perm"], True)
    a, b = record["left"], record["right"]
    assert len(a) == len(b) == 23 and set(a+b) <= set("01")
    assert all(a[i] == "1" or b[d] == "1" or scores[i][d] < q for i in R for d in R)
    achieved = sum(scores[i][p[i]] >= q for i in R)
    direct = sum(scores[i][i] >= q for i in R)
    assert (a+b).count("1") == achieved
    equals(record, maximum=achieved, direct=direct)
    return achieved


def volume(record, outcomes, cases):
    m = costs(outcomes, cases)
    value = assignment(record, m, "gain")
    distinct = sum(len({x for x in outcomes[j] if x >= 0}) for j in cases)
    equals(record, histories=len(cases), valid=sum(map(sum, m)), upper=distinct)
    assert value <= distinct
    return value, m


def widths(byname, total, each, timing):
    data = {}
    for t in ("pooled", "minimum", "branches"):
        m = []
        for i in R:
            row = []
            for d in R:
                if t == "branches":
                    hit = sum(timing[g][i][d] == len(ONE[g]) for g in BRANCH)
                    score = F(hit, 74)
                elif t == "minimum":
                    score = min(F(mat[i][d], len(TWO[k])) for k, mat in each.items())
                else:
                    score = F(total[i][d], 270)
                row.append(score)
            m.append(row)
        expected = set(LEVELS).union(itertools.chain.from_iterable(m))
        seen = set()
        for r in byname[t]:
            q = F(int(r["num"]), int(r["den"]))
            assert q not in seen and (q.numerator, q.denominator) == (int(r["num"]), int(r["den"]))
            data[t, q] = cover(r, m, q)
            seen.add(q)
        assert expected == seen
    assert len(data) == sum(map(len, byname.values()))
    for q in LEVELS:
        assert data["minimum", q] <= data["pooled", q]
    return len(data)


def before(tag, outcomes, detail, subset, aggregate, common, per_service):
    fields = ("services", "fixed", "ahead", "after", "actual", "choose", "oracle",
              "good", "possible", "perfect")
    certs = {}
    checks = 0
    for g, jobs in ONE.items():
        r = detail[tag, str(g)]
        m = costs(outcomes, jobs)
        certs[g] = m
        assignment(r, m, "ahead")
        origin = HELD[g][2]
        direct = m[origin][origin]
        options = m[origin]
        future = sum(origin in outcomes[j] for j in jobs)
        width = sum(len({i for i in outcomes[j] if i >= 0}) for j in jobs)
        equals(r, origin=origin, services=len(jobs), after=width, actual=direct,
               choose=max(options), oracle=future, good=(direct == len(jobs)),
               possible=(max(options) == len(jobs)), perfect=(future == len(jobs)),
               options=options.count(len(jobs)), pick=options.index(max(options)))
        checks += 1
    for panel in ("all", "several"):
        keys = list(ONE) if panel == "all" else BRANCH
        sub = {k: sum(int(detail[tag, str(g)][k]) for g in keys) for k in fields}
        if panel == "all":
            sub.update(common=common, service=per_service)
        else:
            branch = [j for j in N if FIRST[j] in BRANCH]
            name = "all"
            shared = assignment(subset[tag, name], costs(outcomes, branch), "gain")
            partial = 0
            valid = {"all"}
            for k in TWO:
                chosen = [j for j in branch if SERVE[j] == k]
                if chosen:
                    partial += assignment(subset[tag, str(k)], costs(outcomes, chosen), "gain")
                    valid.add(str(k))
            assert {k for label, k in subset if label == tag} == valid
            checks += len(valid)
            sub.update(common=shared, service=partial)
        equals(aggregate[tag, panel], prompts=len(keys), **sub)
    return certs, checks


def check(sources, key):
    original, items, summary, mapping, first, branch, total, profile = [a[key] for a in sources]
    assert len(items) == 1890 and len(summary) == 21 and len(mapping) == 396
    assert len(original) == 270 and len(first) == 600 and len(total) == 12
    records = index(items, "channel", "j")
    stages = index(summary, "channel", "stage")
    matrices = index(mapping, "channel", "stage", "service")
    detail = index(first, "channel", "first_i")
    subset = index(branch, "channel", "service")
    aggregate = index(total, "channel", "panel")
    widths_by_q = {c: defaultdict(list) for c in QUESTIONS}
    for r in profile:
        widths_by_q[r["channel"]][r["criterion"]].append(r)
    for j, r in enumerate(original):
        equals(r, j=j, first_i=PAIRS[j][0], next_i=PAIRS[j][1], middle=ORIGIN[j], end=GOAL[j])
        assert r["state"] == original[ONE[FIRST[j]][0]]["state"]
    n = count = 0
    for c in (*QUESTIONS, "conflict"):
        data = [records[c, str(j)] for j in N]
        assert all(r["source"] == original[j]["record"] for j, r in enumerate(data))
        for stage in STAGES:
            final = to_origins(data, stage)
            r = stages[c, stage]
            true = [ORIGIN[j] in final[j] for j in N]
            seen = [final[j][ORIGIN[j]] == ORIGIN[j] for j in N]
            right = [sum(x == (ORIGIN[j] if c == "conflict" else d)
                         for d, x in enumerate(row)) for j, row in enumerate(final)]
            errors = Counter(x for row in final for x in row if x < 0)
            equals(r, total=6210, direct=sum(right), target=sum(seen), oracle=sum(true),
                   valid=6210-errors.total(), ties=errors[-3], stops=errors[-2], invalid=errors[-1],
                   all_right=right.count(23), none=right.count(0),
                   target_pairs=sum(all(seen[j:j+2]) for j in range(0, 270, 2)),
                   oracle_pairs=sum(all(true[j:j+2]) for j in range(0, 270, 2)))
            if c == "conflict":
                equals(r, common=-1, service=-1, local=-1)
                continue
            value, weights = volume(matrices[c, stage, "all"], final, N)
            groups = {s: volume(matrices[c, stage, str(s)], final, jobs) for s, jobs in TWO.items()}
            separate = sum(q for q, _ in groups.values())
            high = sum(len({x for x in row if x >= 0}) for row in final)
            equals(r, common=value, service=separate, local=high)
            n += 1 + len(groups)
            if stage == "complete":
                before_matrices, extra = before(c, final, detail, subset, aggregate, value, separate)
                n += extra
                tables = {k: m for k, (_, m) in groups.items()}
                count += widths(widths_by_q[c], weights, tables, before_matrices)
    assert n == len(mapping)+len(first)+len(branch) and count == len(profile)
    return n, count


def audit(reverse):
    t = time.monotonic()
    sources = [load(k) for k in ("milepost_onward", "inkrelay_items", "inkrelay_summary",
               "inkrelay_mapping", "replyseal_assignments", "replyseal_subsets",
               "replyseal_summary", "replyseal_width")]
    overall = {}
    for key in reversed(SEEDS) if reverse else SEEDS:
        quantities = check(sources, key)
        overall[" ".join(key)] = quantities
        print(*key, *quantities, flush=True)
    print("Independent certificates", *[sum(col) for col in zip(*overall.values())],
          digest(sorted(overall.items())), round(time.monotonic()-t, 3), flush=True)


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert sys.argv[1:] in ([], ["--reverse"])
    audit(bool(sys.argv[1:]))
