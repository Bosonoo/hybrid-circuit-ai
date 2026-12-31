"""Standard-library scoring from all published WRITEBACK choices.

The forward calculation and reverse traversal use the same public
observations. No parameters or training library are loaded.
"""
import argparse
from collections import Counter, defaultdict
import csv
import io
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import writeback_cases as c
from inkrelay_bounds import assess, verify

MEASURES = HERE/"metrics"
MODES = ("null", *c.ARMS)
PAIRED = tuple(key+"_"+how for key in c.BRANCHES for how in ("own", "swap"))
FRONT = ("sent", "first", *PAIRED)
SYMBOLS = c.c.SYMBOLS


def code(x):
    assert type(x) is int and -1 <= x < 23
    return SYMBOLS[x]


def parse(symbols, n):
    assert len(symbols) == n and set(symbols) <= set(SYMBOLS)
    return [-1 if x == "x" else SYMBOLS.index(x) for x in symbols]


def render(rows):
    assert rows
    out = io.StringIO(newline="")
    keys = list(rows[0])
    doc = csv.DictWriter(out, fieldnames=keys, lineterminator="\n")
    doc.writeheader()
    for r in rows:
        assert set(r) == set(keys)
        doc.writerow(r)
    raw = out.getvalue().encode("ascii")
    assert len(raw) < 990000
    return raw


def table(name):
    return MEASURES/("writeback_" + name + "_001.csv")


def issue(tables, write=False):
    material = {table(name): render(rows) for name, rows in tables.items()}
    if write:
        assert not any(f.exists() for f in material)
        for f, blob in material.items():
            with f.open("xb") as stream:
                stream.write(blob)
    for f, blob in material.items():
        assert f.read_bytes() == blob, f.name


def read(name):
    with table(name).open(encoding="ascii", newline="") as h:
        out = list(csv.DictReader(h))
    assert render(out) == table(name).read_bytes()
    return out


def attempts():
    """Rebuild compact numerical records including actually fed first choices."""
    output = defaultdict(dict)
    for r in read("items"):
        i, a, part, j = int(r["seed"]), r["arm"], r["panel"], int(r["j"])
        assert i in c.SEEDS and a in MODES
        assert (int(r["left"]), int(r["right"])) == c.exams()[part][j]
        row = dict(zip(FRONT, parse(r["decisions"], len(FRONT)), strict=True))
        assert row["sent"] >= 0 and row["first"] in (-1, row["sent"])
        k = (i, a, part)
        assert j not in output[k]
        output[k][j] = row
    done = set()
    for r in read("alphabet"):
        i, a, j = int(r["seed"]), r["arm"], int(r["j"])
        key = (i, a, j)
        assert key not in done
        done.add(key)
        row = output[i, a, "onward"][j]
        for f in c.SWEEPS:
            row[f] = parse(r[f], 23)
    assert len(done) == 4050
    found = {}
    for i in c.SEEDS:
        for arm in MODES:
            for panel in c.PANELS:
                k = (i, arm, panel)
                n = len(c.exams()[panel])
                assert k in output and set(output[k]) == set(range(n))
                found[k] = [output[k][j] for j in range(n)]
                assert [(r["sent"], r["first"]) for r in found[k]] == [
                    (r["sent"], r["first"]) for r in found[i, "null", panel]]
    assert set(output) == set(found)
    return found


def history(part, j, rows):
    a, b = c.exams()[part][j]
    k, l = c.exams()[part][j ^ 1]
    prior = c.HELD[a][2]
    origin, service, dest = c.HELD[b]
    other, s2, alt = c.HELD[l]
    assert prior == origin != other == c.HELD[k][2] and dest != alt and s2 == service
    r, twin = rows[j], rows[j ^ 1]
    assert r["sent"] in c.RANGE and r["first"] in (r["sent"], -1)
    if part == "onward":
        assert r["recall"][r["sent"]] == r["refer_own"]
        assert r["recall"][twin["sent"]] == r["refer_swap"]
        assert r["visible"][origin] == r["name_own"] and r["visible"][other] == r["redirect_own"]
        assert r["interfere"][r["sent"]] == r["name_own"]
        assert r["interfere"][twin["sent"]] == r["name_swap"]
    first = r["first"] == origin
    refer = r["refer_own"] == dest
    named = r["name_own"] == dest
    redirected = r["redirect_own"] == alt
    ordinary = first and refer and named and redirected
    transfer = r["refer_swap"] == alt
    protect = r["name_swap"] == dest
    override = r["redirect_swap"] == alt
    return dict(first=first, refer=refer, named=named, redirect=redirected, all=ordinary,
                first_refer=first and refer, first_name=first and named, first_redirect=first and redirected,
                access=first and refer and transfer, name_kept=named and protect,
                redirect_kept=redirected and override, joint=ordinary and transfer and protect and override,
                redirect_old=r["redirect_own"] == dest, nochange=r["redirect_own"] == r["name_own"])


def flags(panel, rows):
    assert len(rows) == len(c.exams()[panel])
    trip = [history(panel, j, rows) for j in range(len(rows))]
    pair = [{k: a[k] and b[k] for k in a} for a, b in zip(trip[::2], trip[1::2], strict=True)]
    return trip, pair


def recoding(rows, reverse):
    order = range(len(rows)-1, -1, -1) if reverse else range(len(rows))
    records, services = [], []
    counters = Counter()
    for j in order:
        r = rows[j]
        _, b = c.exams()["onward"][j]
        origin, s, expected = c.HELD[b]
        row = [c.UNDO[y, s] if y >= 0 else -1 for y in r["recall"]]
        records.append(row)
        services.append(s)
        visible = [v == c.TABLE[x, s] for x, v in enumerate(r["visible"])]
        same = [v == expected for v in r["interfere"]]
        assert expected == c.TABLE[origin, s]
        counters.update(dict(visible=sum(visible), all_visible=all(visible),
                             fixed=sum(same), all_fixed=all(same),
                             stable=len(set(r["interfere"])) == 1, changes=len(set(row)) > 1,
                             ties_visible=r["visible"].count(-1), ties_fixed=r["interfere"].count(-1),
                             ties_recall=row.count(-1)))
    (direct, shared, service, local), sizes, certs = assess(records, services)
    assert len(certs) == 22 and len(records) == 270
    assert sum(sizes.values()) == 270
    cert = {}
    for key, (n, raw, valid, upper, matrix, proof) in certs.items():
        t = verify(matrix, proof)
        cert[str(key)] = dict(n=n, direct=raw, valid=valid, local=upper, best=t,
                              permutation="".join(map(code, proof[1])),
                              left=".".join(str(z) for z in proof[2]),
                              right=".".join(str(z) for z in proof[3]))
    return (dict(total=6210, direct=direct, shared=shared, service=service, local=local,
                 **counters), cert, sizes)


def decisions(delta, n):
    """Award an outcome only subject to the same conjunctive test on each seed."""
    target, gain = (108, 27) if n == 135 else (32, 8)
    a, v = delta["agree"], delta["vary"]
    same = lambda k: sum(bool(p[k] and q[k]) for p, q in zip(a, v, strict=True))
    left = lambda k: sum(p[k] for p in a)
    right = lambda k: sum(p[k] for p in v)
    assert len(a) == len(v) == n
    aim = right("all") >= target and right("all") - left("all") >= gain
    preserve = all(20*same(k) >= 19*left(k) for k in ("refer", "named"))
    assert all([t["first"] for t in a] == [t["first"] for t in data] for data in delta.values())
    proof = dict(pairs=n, before=left("all"), after=right("all"),
                 gain=right("all")-left("all"), repairs=right("all")-same("all"),
                 spoils=left("all")-same("all"), kept_refer=same("refer"), prior_refer=left("refer"),
                 kept_name=same("named"), prior_name=left("named"), retains=int(preserve),
                 switch=right("joint"))
    if n == 135:
        proof.update(primary=int(aim and preserve), controlled=int(right("joint") >= 100))
    else:
        proof.update(transfer=int(aim))
    return proof


def score(found, reverse=False):
    output = defaultdict(list)
    for i in c.SEEDS:
        for part in c.PANELS:
            delta = {}
            for arm in MODES:
                key = dict(seed=i, arm=arm, panel=part)
                records = found[i, arm, part]
                trip, pairs = flags(part, records)
                delta[arm] = pairs
                for unit, values in (("history", trip), ("pair", pairs)):
                    out = {k: sum(r[k] for r in values) for k in trip[0]}
                    output["summary"].append(dict(**key, unit=unit, count=len(values), **out))
                ties = {k: sum(r[k] == -1 for r in records) for k in FRONT}
                output["ties"].append(dict(**key, **ties))
                if part == "onward":
                    stat, cert, hist = recoding(records, reverse)
                    output["bounds"].append(dict(**key, **stat))
                    for s in sorted(cert):
                        output["proof"].append(dict(**key, service=s, **cert[s]))
                    for level in range(24):
                        output["images"].append(dict(**key, width=level, histories=hist[level]))
            n = len(delta["null"])
            label = "main" if part == "onward" else "extra"
            output[label].append(dict(seed=i, **decisions(delta, n)))
            for a in MODES:
                for b in MODES:
                    if a == b:
                        continue
                    for metric in delta[a][0]:
                        count = Counter((int(u[metric]), int(v[metric])) for u, v in
                                        zip(delta[a], delta[b], strict=True))
                        output["pairs"].append(dict(seed=i, panel=part, source=a, variant=b,
                                                     metric=metric, count=n, both=count[1, 1],
                                                     repairs=count[0, 1], spoils=count[1, 0], neither=count[0, 0]))
    return output


def run(reverse=False, write=False):
    out = score(attempts(), reverse)
    issue(out, write)
    main, extra = out["main"], out["extra"]
    print("WRITEBACK", "main", main)
    print("WRITEBACK", "extra", extra)
    print("All three", dict(primary=all(r["primary"] for r in main),
        controlled=all(r["controlled"] for r in main),
        transfer=all(r["transfer"] for r in extra)), flush=True)


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    assert not (args.reverse and args.write)
    run(args.reverse, args.write)
