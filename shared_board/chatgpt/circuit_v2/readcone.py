"""READCONE. Recount archived enclosures without weights or model imports.

Default mode verifies byte-for-byte derived tables. --write creates absent outputs.
Use --deck to regenerate the synthetic decks (requires the original dependencies).
No synthetic target strings or model arrays are exported here.
"""
import argparse
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from math import isfinite, isclose
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / "metrics"
PIN = "492a6f1653cbeab7e9f7a8db465e4c29f07122b9"
SOURCES = {
    "dovetail_cases": "9c5fd0ddb1ccbd3c358077773e55e5127c9e4012d0b73424718bcaafd3de410f",
    "dovetail_fits": "96730144d6aa40ac747639ae51f280dda59fc8069dccc7881fd928e8045a3c10",
    "foothold_actions": "1021acb48cef677b39876da4e4c06ba14b33aa19d1e1b42c5e42e77afd71524f",
    "foothold_bounds": "867f14386a7e37c54d9498035329883906e0b33597f92fe1109c595f068ad382",
    "foothold_cross": "096d0ab5958022b3f4632548f03b090f4d6c9be09c4520a99214102a328a3726",
    "foothold_decisions": "bf3294666daaab98d7784010a0e2250b98af37511cbf619f27ee5b87dd40ef0a",
    "foothold_details_01": "c4a8a39ec3ab8e4bb55caad7503740dc82cf177352732f561d08e3d49212fe94",
    "foothold_details_02": "b5a75fc7f3fba72dbc77893eae4da4f3c115f38ed8a0de593cb093514312a254",
    "foothold_details_03": "5cbebd77196e64e5b43727c1ea917f432ecefef6811fe015b9fd61c7151cdfd2",
    "foothold_receipts": "b4fada92a7c760feabc87522474cbfa9d79888a3c10a6a4c3d627335bd0aa6ec",
}
FAMILIES = ("balladlarge", "briefbase", "equalres")
STAGES = ("account", "gap", "plain", "delay", "ask")
QUERIES = ("plain", "delay", "ask")
EDGES = (("account", "gap"), ("account", "plain"), ("account", "ask"), ("gap", "delay"))
EPS = (1e-7, 1e-5, 1e-3)
G = 12.
CELLS = tuple(product(range(48), range(2), range(3)))
N = len(CELLS)


def checked(data, key):
    # Text fixtures on a CRLF checkout can differ from the original Git blobs.
    raw = data.replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SOURCES[key]:
        raise ValueError("input differs from the pinned public study: " + key)
    return list(DictReader(StringIO(raw.decode("utf8"))))


def get(name):
    return checked((DATA / (name + ".csv")).read_bytes(), name)


def index(rows, *keys):
    result = {tuple(v[k] for k in keys): v for v in rows}
    assert len(result) == len(rows)
    return result


def verify_metadata(regenerate=False):
    rec = index(get("foothold_receipts"), "family", "seed")
    assert set(rec) == set(product(FAMILIES, ("1", "2", "3")))
    weights = index([v for v in get("dovetail_fits") if v["mode"] == "both"],
                    "family", "seed")
    assert set(weights) == set(rec)
    assert len(set(x["input_hash"] for x in rec.values())) == 1
    assert all(len(set(x[tag] for x in rec.values())) == 9 for tag in ("trace", "cfg", "source"))
    for k, x in rec.items():
        assert x["source"] == weights[k]["weights"]
        assert float(x["initial_drift"]) < .0005
        assert float(x["margin"]) == EPS[1] and float(x["tolerance"]) == 1e-6
        for name in ("foothold_run", "foothold_lp", "dovetail_cell", "dovetail_run",
                     "dovetail_sense", "dovetail_train"):
            b = (HERE / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
            assert sha256(b).hexdigest() == x[name], name
    original = {x["panel"]: x for x in get("dovetail_cases")}
    assert all(int(original[q]["n"]) == N for q in QUERIES)
    if regenerate:
        sys.path.insert(0, str(HERE))
        import dovetail_cases as d
        panels = {q: d.deck(q) for q in QUERIES}
        ident = sha256(json.dumps(panels, sort_keys=True, allow_nan=False).encode()).hexdigest()
        assert all(x["input_hash"] == ident for x in rec.values())
        history = set()
        for j, (v, w, z) in enumerate(zip(*(panels[q] for q in QUERIES), strict=True)):
            assert (v["pair"], v["side"], v["role"]) == CELLS[j]
            assert v["texts"] == w["texts"][::2] and v["texts"][0] == z["texts"][0]
            assert v["texts"][-1] != z["texts"][-1]
            assert all(v[k] == w[k] == z[k] for k in v if k != "texts")
            history.add(v["texts"][0])
        assert len(history) == 96
        print("Rebuilt synthetic decks", ident, "distinct accounts", len(history))


def sign(z, eps):
    return 1 if z["lower"] > eps else -1 if z["upper"] < -eps else 0


def replacement(old_lower, new_upper, gain=G, error=0.):
    """Necessary peak replacement for a strict loss. Inputs are logit differences."""
    if not (gain > 0 and error >= 0 and old_lower > 0 > new_upper):
        raise ValueError("strict loss and positive gain required")
    return max(0., (old_lower - new_upper - error) / (gain + old_lower))


def records(reverse=False):
    rows = [r for i in (1, 2, 3) for r in get(f"foothold_details_{i:02}")]
    assert len(rows) == 9 * 5 * N
    t = defaultdict(dict)
    for row in (reversed(rows) if reverse else rows):
        v = {k: int(x) for k, x in row.items()
             if k not in ("family", "seed", "stage", "lower", "upper")}
        lo, hi = (float(row[k]) for k in ("lower", "upper"))
        assert isfinite(lo) and isfinite(hi) and -G-.0001 <= lo <= hi <= G+.0001
        assert hi - lo <= 1e-6 and 0 <= v["steps"] <= 1000
        assert all(v[q] in (0, 1) for q in (*QUERIES, "witness", "action"))
        assert v["task"] in (3, 4)
        v.update(lower=lo, upper=hi)
        group = row["family"], row["seed"], row["stage"]
        where = v["pair"], v["side"], v["role"]
        assert where not in t[group]
        t[group][where] = v
        if lo > EPS[1]:
            assert v["witness"] == 1
        if hi < -EPS[1]:
            assert not any(v[k] for k in ("witness", *QUERIES))
    assert set(t) == set(product(FAMILIES, ("1", "2", "3"), STAGES))
    assert all(set(u) == set(CELLS) for u in t.values())
    # The three role branches have different targets. Equal margins are NOT expected.
    # The shared inputs are a design and code guarantee, not proved by a margin alone.
    for j, side, role in CELLS:
        assert all(z[j, side, role]["task"] == 3 + ((j // 8 + j + role) % 2)
                   for z in t.values())
    for f, i in product(FAMILIES, ("1", "2", "3")):
        for u, v in [("plain", "account"), ("delay", "gap")]:
            assert all(t[f, i, u][j]["action"] == t[f, i, v][j]["action"] for j in CELLS)
    return t


def n_groups(flags, size=6, any_hit=False):
    assert len(flags) == N and size in (3, 6)
    return sum((any if any_hit else all)(flags[j:j+size]) for j in range(0, N, size))


def compare(target, measures):
    for k, x in measures.items():
        if isinstance(x, str):
            assert x == target[k], (target, k, x)
        elif isinstance(x, float):
            assert isclose(x, float(target[k]), abs_tol=1e-12, rel_tol=1e-12), (k, x)
        else:
            assert int(target[k]) == x, (k, x, target)


def regrade(t):
    bounds = index(get("foothold_bounds"), "family", "seed", "stage")
    scores = index(get("foothold_cross"), "family", "seed", "stage", "query")
    choices = index(get("foothold_decisions"), "family", "seed")
    assert set(bounds) == set(t) and set(scores) == {(*k, q) for k in t for q in QUERIES}
    actions = get("foothold_actions")
    assert len(actions) == 9 * 7
    for k in sorted(t):
        rows = [t[k][j] for j in CELLS]
        stage = k[-1]
        own = {"account": "plain", "gap": "delay"}.get(stage, stage)
        prior = [r[own] for r in rows]
        usable = [r["action"] for r in rows]
        base = [a and b for a, b in zip(prior, usable)]
        states = [sign(v, EPS[1]) for v in rows]
        compare(bounds[k], dict(n=N, reachable=states.count(1), impossible=states.count(-1),
            border=states.count(0), border_witness=sum(r["witness"] for r, a in zip(rows, states) if not a),
            native=sum(prior), action=sum(usable), action_groups=n_groups(usable),
            strict=sum(base), complete=n_groups(base),
            ceiling=n_groups([ok and a != -1 for ok, a in zip(usable, states)]),
            margin=median(v["lower"] for v in rows), max_gap=max(v["upper"]-v["lower"] for v in rows),
            pivots=max(v["steps"] for v in rows)))
        if stage in QUERIES:
            lines = [int(z["correct"]) for z in actions
                     if (z["family"], z["seed"], z["panel"]) == k]
            assert len(lines) == (3 if stage == "delay" else 2)
            assert max(0, N-sum(N-u for u in lines)) <= sum(usable) <= min(lines)
        for q in QUERIES:
            new = [r[q] for r in rows]
            passed = [a and b for a, b in zip(new, usable)]
            compare(scores[(*k, q)], dict(original=own, n=N, base=sum(prior), names=sum(new),
                 groups=n_groups(new), repaired=sum(a and not b for a, b in zip(new, prior)),
                 spoiled=sum(b and not a for a, b in zip(new, prior)), strict=sum(passed),
                 complete=n_groups(passed)))
    assert len(choices) == 9
    for f, i in choices:
        def value(key, col):
            return int(bounds[f, i, key][col])
        a = value("account", "reachable")
        b = value("gap", "reachable")
        d = value("delay", "native")
        c = N-value("gap", "impossible")
        def gain(label):
            return int(scores[f, i, label, "plain"]["names"]) - value(label, "native")
        compare(choices[f, i], dict(n=N, account=a, gap=b, gap_possible=c,
             delayed=value("delay", "reachable"), own_delay=d, ceiling_groups=value("delay", "ceiling"),
             delay_net=gain("delay"), ask_net=gain("ask"), p_initial=int(a >= 260), p_write=int(b < 144),
             p_ask=int(gain("ask") >= 144), p_query=int(gain("delay") < 30), protect=int(c < 144),
             test_return=int(b >= 231 and gain("delay") >= 72)))


def transitions(x, y, eps):
    statuses = [(sign(x[k], eps), sign(y[k], eps)) for k in CELLS]
    tab = Counter(statuses)
    lost = [pair == (1, -1) for pair in statuses]
    req = [replacement(x[k]["lower"], y[k]["upper"]) if flag else 0.
           for k, flag in zip(CELLS, lost)]
    values = sorted(v for v in req if v > 0)
    assert len(values) == sum(lost)
    assert not values or values[-1] <= 1 + 1e-5
    hist = [max(req[j:j+3]) for j in range(0, N, 3)]
    full = [max(req[j:j+6]) for j in range(0, N, 6)]
    def ppm(v):
        return round(1_000_000 * v)
    def each(stat):
        return ppm(stat(values)) if values else -1
    def many(threshold):
        return sum(z >= threshold for z in req)
    # Sensitivity to a per-logit-difference perturbation in the after state.
    robust = sum(replacement(x[k]["lower"], y[k]["upper"], error=.01) >= .25
                 for k, flag in zip(CELLS, lost) if flag)
    d = {s+t: tab[a, b] for a, s in [(1, "p"), (0, "u"), (-1, "n")]
         for b, t in [(1, "p"), (0, "u"), (-1, "n")]}
    assert sum(d.values()) == N and d["pn"] == len(values)
    return dict(**d, any_history=n_groups(lost, 3, True), all_history=n_groups(lost, 3),
                any_group=n_groups(lost, 6, True), all_group=n_groups(lost),
                min_ppm=each(min), median_ppm=each(median), max_ppm=each(max),
                ge25=many(.25), ge50=many(.50), ge75=many(.75), ge25_eps01=robust,
                histories_ge25=sum(v >= .25 for v in hist),
                groups_ge25=sum(v >= .25 for v in full),
                median_history_ppm=ppm(median(hist)), median_group_ppm=ppm(median(full)))


def analyze(t):
    out = defaultdict(list)
    for f, i in sorted({k[:2] for k in t}):
        for eps in EPS:
            meta = dict(family=f, seed=i, eps=eps)
            for old, new in EDGES:
                x, y = t[f, i, old], t[f, i, new]
                row = transitions(x, y, eps)
                out["edges"].append(dict(**meta, before=old, after=new, **row))
                if old == "account" and new == "gap":
                    out["checks"].append(dict(**meta, loss=row["pn"], quarter=row["ge25"],
                        majority=int(row["pn"] >= N//2),
                        scale=int(row["pn"] > 0 and row["ge25"] * 2 >= row["pn"])))
            paired = []
            for q in QUERIES:
                v = [t[f, i, q][k] for k in CELLS]
                bad = [z for z in v if not z[q]]
                p = sum(sign(z, eps) == 1 for z in bad)
                u = sum(sign(z, eps) == 0 for z in bad)
                a = [sign(z, eps) == 1 and not z[q] for z in v]
                n = [sign(z, eps) == -1 and not z[q] for z in v]
                out["misses"].append(dict(**meta, panel=q, misses=len(bad),
                    feasible=p, excluded=len(bad)-p-u, borderline=u,
                    feasible_any_groups=n_groups(a, any_hit=True),
                    excluded_any_groups=n_groups(n, any_hit=True),
                    excluded_all_groups=n_groups(n), hit_but_negative=sum(
                        z[q] and sign(z, eps) == -1 for z in v)))
                if q != "plain":
                    out["checks"][-1][q+"_miss"] = len(bad)
                    out["checks"][-1][q+"_accessible"] = p
                    out["checks"][-1][q+"_prediction"] = int(
                        2*p > len(bad) if q == "ask" else 2*p < len(bad))
            for j in range(48):
                group = [k for k in CELLS if k[0] == j]
                # Difference among ALL matched cases. No conditioning on a hit.
                def nl(q):
                    return sum(sign(t[f, i, "account"][k], eps) > 0 and
                               sign(t[f, i, q][k], eps) < 0 for k in group)
                def repair(q):
                    return sum(t[f, i, q][k]["plain"] - t[f, i, q][k][q] for k in group)
                gap = nl("gap") - nl("ask")
                contrast = repair("ask") - repair("delay")
                paired.append((gap, contrast))
            def tally(seq, prefix):
                return {prefix+"_up": sum(a > 0 for a in seq),
                        prefix+"_equal": seq.count(0), prefix+"_down": sum(a < 0 for a in seq),
                        prefix+"_total": sum(seq), prefix+"_loo_low": sum(seq) - max(seq),
                        prefix+"_loo_high": sum(seq) - min(seq)}
            out["pairs"].append(dict(**meta, **tally([a for a, _ in paired], "gap_minus_ask"),
                                     **tally([b for _, b in paired], "gain_ask_minus_delay")))
    return out


def store(rows, write):
    for k, data in rows.items():
        stream = StringIO(newline="")
        w = DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
        raw = stream.getvalue().encode("utf8")
        dest = DATA / ("readcone_" + k + "_001.csv")
        if write and not dest.exists():
            with dest.open("xb") as fd:
                fd.write(raw)
        assert dest.read_bytes().replace(b"\r\n", b"\n") == raw, dest.name
        print(k, len(data), sha256(raw).hexdigest())


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--deck", action="store_true")
    args = p.parse_args()
    verify_metadata(args.deck)
    t = records()
    regrade(t)
    out = analyze(t)
    back = records(True)
    regrade(back)
    assert out == analyze(back)
    store(out, args.write)
    print("Original summaries verified. This recount cannot recertify private raw states.")


if __name__ == "__main__":
    main()
