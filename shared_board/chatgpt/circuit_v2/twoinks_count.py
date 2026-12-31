"""TWOINKS. Count immutable full-alphabet decisions. Standard library only."""
import argparse
from collections import Counter, defaultdict
from itertools import permutations
import sys
from pathlib import Path
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
import writeback_public as a
from writeback_public import c, assess, verify
import inkrelay_count as r

FAMILY = "twoinks"
BITS = (1, 2, 4)
ALL = tuple(range(8))
WIDTH = 23
QUESTIONS = (*c.BRANCHES, "three")
assert c.BRANCHES == ("refer", "name", "redirect")
ROWS = 5220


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


def game(value):
    """Integer decomposition. Mobius coefficients include the constant.
    Shapley numerators count increments in all six orders, denominator 6.
    """
    assert set(value) == set(ALL)
    terms = {}
    credit = {k: 0 for k in BITS}
    for k in ALL:
        terms[k] = value[k] - sum(v for j, v in terms.items() if j & k == j)
    for k in ALL:
        assert value[k] == sum(terms[z] for z in ALL if z & k == z)
    for path in permutations(BITS):
        here = 0
        for bit in path:
            credit[bit] += value[here | bit] - value[here]
            here |= bit
    for bit in BITS:
        assert credit[bit] == sum((6//k.bit_count())*v for k, v in terms.items() if k & bit)
    assert sum(credit.values()) == 6*(value[7]-value[0])
    return dict(**{f"interaction{k}": terms[k] for k in ALL},
                **{f"share6_{k}": credit[k] for k in BITS})


def decode(symbols):
    assert len(symbols) == 8*3*WIDTH
    return tuple(tuple(a.parse(symbols[n*WIDTH:(n+1)*WIDTH], WIDTH)
                       for n in range(3*k, 3*k+3)) for k in ALL)


def audit(row, mate, q, null):
    """0, actual donor, prior mate swap, earlier sweeps and zero-copy control."""
    assert len(q) == 8
    for idx, branch in enumerate(c.BRANCHES):
        own = row[branch+"_own"]
        assert q[0][idx] == [own]*WIDTH
        assert all(q[k][idx][row["sent"]] == own for k in ALL)
        assert q[4][idx][mate["sent"]] == row[branch+"_swap"]
        if null:
            assert all(q[k][idx] == q[k & 1][idx] for k in ALL)
    if "recall" in row:
        assert q[4][0] == row["recall"] and q[4][1] == row["interfere"]


def changed(x, y):
    assert len(x) == len(y)
    pairs = Counter(zip(x, y, strict=True))
    assert not set(pairs)-{(0, 1), (1, 0), (0, 0), (1, 1)}
    return dict(n=len(x), before=sum(x), after=sum(y), repairs=pairs[0, 1], spoils=pairs[1, 0],
                same_yes=pairs[1, 1], same_no=pairs[0, 0])


def criterion(ordinary, late, both):
    assert 0 <= both <= ordinary and 0 <= late <= ordinary
    delta = both-late
    return dict(available=ordinary-late, gain=delta,
                recovered=int(ordinary > late and 2*delta >= ordinary-late))


def load_inputs():
    earlier = a.attempts()
    answers = r.rows("items", FAMILY)
    runs = r.rows("runs", FAMILY)
    index = {(int(x["seed"]), x["arm"], x["panel"]): x for x in r.rows("checks", "writeback")}
    assert set(earlier) == set(index) and len(runs) == len(earlier) == 30
    assert len(answers) == ROWS
    rows = defaultdict(list)
    for row in answers:
        key = int(row["seed"]), row["arm"], row["panel"]
        assert int(row["j"]) == len(rows[key])
        rows[key].append(row["paths"])
    assert set(rows) == set(earlier)
    seen = set()
    for receipt in runs:
        key = int(receipt["seed"]), receipt["arm"], receipt["panel"]
        assert key not in seen
        seen.add(key)
        assert len(earlier[key]) == len(rows[key]) == int(receipt["histories"])
        assert receipt["writer"] == index[key]["model"] and receipt["prior"] == index[key]["digest"]
        assert receipt["choices"] == c.c.seal(rows[key])
        assert r.reference(receipt["programs"]) and r.reference(receipt["cohort"])
        assert 0 <= float(receipt["gap"])
    assert seen == set(earlier)
    return earlier, rows


def score(key, gold, data, output, reverse):
    seed, arm, panel = key
    tag = dict(seed=seed, arm=arm, panel=panel)
    trips = c.exams()[panel]
    n = len(trips)
    assert len(gold) == n == len(data)
    baseline, pairs = a.flags(panel, gold)
    available = [p["all"] for p in pairs]
    late = [p["joint"] for p in pairs]
    measures = {k: {label: [] for label in QUESTIONS} for k in ALL}
    swapped, bound, error = ({k: [] for k in ALL}, {k: [] for k in ALL}, Counter())
    services = []
    for j in (reversed(range(n)) if reverse else range(n)):
        q = decode(data[j])
        row, other = gold[j], gold[j ^ 1]
        audit(row, other, q, arm == "null")
        first, second = trips[j]
        station, s, y = c.HELD[second]
        after, sibling, alt = c.HELD[trips[j ^ 1][1]]
        assert s == sibling and y != alt and station == c.HELD[first][2] != after
        services.append(s)
        relation = [c.TABLE[d, s] for d in c.RANGE]
        for k in ALL:
            switched = [q[k][0][other["sent"]] == alt, q[k][1][other["sent"]] == y,
                        q[k][2][other["sent"]] == alt]
            swapped[k].append(int(baseline[j]["all"] and all(switched)))
            ref = [c.UNDO[v, s] if v >= 0 else -1 for v in q[k][0]]
            bound[k].append(ref)
            bits = [[int(q[k][label][d] == target) for d, target in enumerate(targets)]
                    for label, targets in enumerate((relation, [y]*WIDTH, [alt]*WIDTH))]
            bits.append([int(all(z)) for z in zip(*bits, strict=True)])
            for label, checks in zip(QUESTIONS, bits, strict=True):
                measures[k][label].extend(checks)
                error[k, label] += int(all(checks))
            error[k, "ties"] += sum(z.count(-1) for z in q[k])
    order = ALL[::-1] if reverse else ALL
    switched = {k: [int(x and z) for x, z in zip(t[::2], t[1::2], strict=True)]
                for k, t in swapped.items()}
    if reverse:
        switched = {k: v[::-1] for k, v in switched.items()}
    assert not any(switched[0]) and switched[4] == late
    for k in order:
        v = switched[k]
        assert all(not x or y for x, y in zip(v, available, strict=True))
        tag2 = dict(**tag, mask=k)
        output["pairs"].append(dict(**tag2, possible=sum(available),
            **changed(late, v), **criterion(sum(available), sum(late), sum(v))))
        (fixed, best, service, upper), counts, certificates = assess(bound[k], services)
        assert sum(measures[k]["refer"]) == fixed
        n0, direct, valid, local, matrix, proof = certificates["all"]
        assert (n0, direct, local, verify(matrix, proof)) == (n, fixed, upper, best)
        output["certs"].append(dict(**tag2, identity=fixed, best=best, service=service, local=upper,
            valid=valid, perm="".join(map(a.code, proof[1])),
            left=".".join(map(str, proof[2])), right=".".join(map(str, proof[3]))))
        output["sweep"].append(dict(**tag2, histories=n, total=WIDTH*n,
            **{field: sum(measures[k][field]) for field in QUESTIONS},
            **{"all_"+field: error[k, field] for field in QUESTIONS}, ties=error[k, "ties"]))
    for name in (*QUESTIONS, "joint"):
        table_vals = switched if name == "joint" else {k: measures[k][name] for k in ALL}
        for k in order:
            for bit in BITS:
                if not k & bit:
                    output["edges"].append(dict(**tag, question=name, start=k, add=bit,
                        **changed(table_vals[k], table_vals[k | bit])))
        levels = {k: sum(table_vals[k]) for k in ALL}
        allocation = game(levels)
        output["decomposition"].append(dict(**tag, question=name, n=len(table_vals[0]),
                                             low=levels[0], high=levels[7], **allocation))
    assert sum(available) == sum(x["all"] for x in pairs)
    potential, old, new, write = map(sum, (available, late, switched[7], switched[6]))
    output["summary"].append(dict(**tag, pairs=n//2, ordinary=potential, late=old,
        ew=sum(switched[3]), early=sum(switched[1]), writes=write, coherent=new,
        absolute=int(new >= 100 and new-old >= 27) if panel == "onward" else -1,
        **criterion(potential, old, new), write_gain=write-old,
        write_recovery=criterion(potential, old, write)["recovered"]))


def main(reverse, write, elapsed):
    start = time.monotonic()
    earlier, traces = load_inputs()
    results = defaultdict(list)
    for key in sorted(earlier, reverse=reverse):
        score(key, earlier[key], traces[key], results, reverse)
    for name, rows in results.items():
        rows.sort(key=lambda z: tuple(z.get(k, "") for k in
                  ("seed", "arm", "panel", "question", "mask", "start", "add")))
        table(name, rows, 660, write)
    now = time.monotonic() - start + elapsed
    assert 0 <= elapsed < now < 4500
    print("TWOINKS", round(now, 2), [row for row in results["summary"] if row["arm"] == "vary"])


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--elapsed", type=int, default=0)
    args = p.parse_args()
    assert not (args.write and args.reverse)
    main(args.reverse, args.write, args.elapsed)
