"""RETIME A. Measure sensitivity to a prior bank using only existing synthetic receipts."""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import io
import json
import os
import stat
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fairlead_cases as cases
from loom_counts import rows

SEEDS = (1, 2, 3)
PAIRS = (("before", "after"), ("alone", "before"), ("alone", "after"))
DECK = "eca994506e058f8b7913cd635d60b0d4f657c215611757ca747ce0c8fde76bea"
METRICS = Path(__file__).resolve().parent / "metrics"
PLAN = "0f926efed175f7a0c06bf69bfface3d4014601578b74b2d0a0db37f736a66d4a"


def local_file(home, *parts):
    """Check each existing component before descending. Never resolve a junction."""
    if not home.is_absolute() or ".." in home.parts or (os.name == "nt" and home.drive.upper() != "C:"):
        raise ValueError("Supply an absolute, local data home")
    p = home.joinpath(*parts)
    for x in (*reversed(p.parents), p):
        a = os.lstat(x)
        if stat.S_ISLNK(a.st_mode) or getattr(a, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Linked input")
    if not stat.S_ISREG(a.st_mode):
        raise ValueError("Expected a regular file")
    return p


def proof(home, seed, phase, run):
    # The original proofs are compact canonical JSON. Hash the actual embedded object
    # to compare original and reverse replay without keeping two unpacked exams in RAM.
    p = local_file(home, "v2coxswain28", str(seed), phase + ".json")
    assert 0 < p.stat().st_size < 8 * 2**20
    raw = p.read_bytes()
    if phase == "repeat":
        assert sha256(raw).hexdigest() == run["repeat"]
    prefix = b'{"proof":'
    assert raw.startswith(prefix)
    end = raw.rindex(b',"seconds":')
    meta = json.loads(b'{"proof":null' + raw[end:])
    assert round(meta["seconds"] * 1000) == run[phase + "_ms"]
    digest = sha256(memoryview(raw)[len(prefix):end]).hexdigest()
    assert digest == meta["stamp"] == run["exam"]
    return digest


def verified(kind, runs):
    """Rebuild the original sorted-key per-start list digests from all public rows."""
    hashes = {i: sha256(b"[") for i in SEEDS}
    seen = dict.fromkeys(SEEDS, 0)
    for row in rows(kind, "coxswain"):
        i = row["seed"]
        if seen[i]:
            hashes[i].update(b",")
        seen[i] += 1
        hashes[i].update(json.dumps(row, separators=(",", ":"), sort_keys=True).encode())
        if row.get("mode", "direct") == "direct":
            yield row
    for i in SEEDS:
        assert seen[i] > 0
        hashes[i].update(b"]")
        assert hashes[i].hexdigest() == runs[i][kind], (i, kind)


def load(home=None):
    assert cases.seal() == DECK
    runs = {r["seed"]: r for r in rows("runs", "coxswain")}
    assert tuple(runs) == SEEDS and all(r["deck"] == DECK for r in runs.values())
    if home:
        for i in SEEDS:
            assert proof(home, i, "exam", runs[i]) == proof(home, i, "repeat", runs[i])
    commands = {x["seed"]: x["final"] for x in verified("fits", runs) if x["arm"] == "direct"}
    assert set(commands) == set(SEEDS)
    joint = {x["seed"]: x["command"] for x in rows("models", "pilothouse")}
    for i, weight in joint.items():
        assert commands[i] == weight
    items, questions = {}, {}
    for name, dest in (("items", items), ("queries", questions)):
        for x in verified(name, runs):
            k = (x["seed"], x["panel"], x["length"], x["setting"], x["j"])
            if name == "queries":
                k += (x["slot"],)
            assert k not in dest
            dest[k] = x
    assert len(items) == len(SEEDS) * len(cases.SHAPE) * len(cases.ORDERS) * cases.N
    assert len(questions) == len(items) * 4
    for p, d in cases.SHAPE:
        for j, case in enumerate(cases.tables(p, d)):
            for order in cases.ORDERS:
                prefix = cases.pin(cases.prefix(case, order))
                for i in SEEDS:
                    k = (i, p, d, order, j)
                    it = items[k]
                    assert it["case"] == cases.pin(case) and it["observation"] == prefix
                    assert it["link"] == case[0] and it["commands"].startswith("c")
                    assert len(it["commands"]) == (8 if order == "alone" else 10)
                    q = [questions[k + (n,)] for n in range(4)]
                    assert it["route"] == all(x["complete"] for x in q)
                    for n, x in enumerate(q):
                        assert x["command"] == int(it["commands"][1 + n])
                        assert x["intent"] == (x["command"] == 2 + n % 2)
                        assert x["complete"] == (x["intent"] and x["name"] and x["depth"])
                        assert x["depth"] == (x["hops"] == (d if n % 2 else 1))
                        assert 0 <= x["command"] < 4 and x["confidence"] >= 0
    origins = [dict(seed=i, plan=PLAN, deck=DECK, command=commands[i],
                    pilot_match=int(i in joint), **{k: runs[i][k] for k in
                    ("base", "exam", "repeat", "items", "queries", "fits")}) for i in SEEDS]
    return items, questions, origins


def moved(result, label, old, new):
    assert old in (0, 1) and new in (0, 1)
    for suffix, value in (("_from", old), ("_to", new),
                          ("_up", new > old), ("_down", old > new)):
        k = label + suffix
        result[k] = result.get(k, 0) + int(value)


def compare(result, before, after, a, b):
    def add(key, v):
        result[key] = result.get(key, 0) + int(v)

    assert before["case"] == after["case"] and len(a) == len(b) == 4
    add("cases", 1)
    add("bank_changed", before["memory"] != after["memory"])
    for name in ("route", "examiner", "stop", "avoid", "decline", "prior"):
        moved(result, name, before[name], after[name])
    for k, name in enumerate(("cancel", "absent", "prior"), 5):
        u, v = before["commands"][k], after["commands"][k]
        add(name + "_flip", u != v)
        moved(result, name + "_quiet", u == "1", v == "1")
    for k in (0, 2):
        pair = lambda q: q[k]["complete"] and q[k+1]["complete"]
        moved(result, "pair" + str(1 + k//2), pair(a), pair(b))
    for u, v in zip(a, b, strict=True):
        add("requests", 1)
        flip = u["command"] != v["command"]
        add("command_flip", flip)
        add("wrong_flip", flip and not u["intent"] and not v["intent"])
        add("margin_changed", u["confidence"] != v["confidence"])
        add("margin_abs_sum", abs(u["confidence"] - v["confidence"]))
        for name in ("intent", "scope", "selected", "best", "ideal", "name", "complete", "opposite"):
            moved(result, name, u[name], v[name])
        changed_site = u["selected"] != v["selected"]
        for key, include in (("via_command", flip), ("via_site_status", not flip and changed_site),
                             ("same_status", not flip and not changed_site)):
            add(key + "_up", include and v["complete"] > u["complete"])
            add(key + "_down", include and v["complete"] < u["complete"])
        stable = u["intent"] and v["intent"] and u["selected"] and v["selected"]
        add("both_correct_command_site", stable)
        moved(result, "stable_name", stable and u["name"], stable and v["name"])
        moved(result, "stable_best", stable and u["best"], stable and v["best"])
        moved(result, "stable_complete", stable and u["complete"], stable and v["complete"])


def recount(data, rev=False):
    items, questions, sources = data
    detail, total = [], []
    def sequence(q):
        return reversed(q) if rev else q
    for seed in sequence(SEEDS):
        for first, last in sequence(PAIRS):
            sums = {}
            for p, d in sequence(cases.SHAPE):
                r = {}
                for j in sequence(range(cases.N)):
                    a, b = [(seed, p, d, s, j) for s in (first, last)]
                    qa, qb = [[questions[x + (k,)] for k in range(4)] for x in (a, b)]
                    compare(r, items[a], items[b], qa, qb)
                assert r["command_flip"] == r["intent_up"] + r["intent_down"] + r["wrong_flip"]
                for end in ("up", "down"):
                    assert r["complete_" + end] == sum(r[x + "_" + end] for x in
                        ("via_command", "via_site_status", "same_status"))
                detail.append(dict(seed=seed, first=first, last=last, panel=p, depth=d, **r))
                for k, v in r.items():
                    sums[k] = sums.get(k, 0) + v
            assert sums["cases"] == 288 and sums["requests"] == 1152
            total.append(dict(seed=seed, first=first, last=last, **sums))
    def ordered(q):
        return sorted(q, key=lambda r: (r["seed"], PAIRS.index((r["first"], r["last"])),
                                        r.get("panel", ""), r.get("depth", 0)))
    return {"origins": sources, "orders": ordered(detail), "summary": ordered(total)}


def render(seq):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, list(seq[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(seq)
    return buffer.getvalue().encode("ascii")


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    start = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--home", type=Path, help="Optional local exam and repeat verification")
    parser.add_argument("--write", action="store_true", help="Create missing anonymous count files")
    args = parser.parse_args()
    data = load(args.home)
    result = recount(data)
    assert result == recount(data, True)
    for name, seq in result.items():
        content = render(seq)
        dest = METRICS / ("retime_" + name + "_001.csv")
        assert len(content) < 128 * 2**10
        if args.write and not dest.exists():
            with dest.open("xb") as f:
                f.write(content)
        assert dest.read_bytes().replace(b"\r\n", b"\n") == content
    print("RETIME A", cases.pin(result), "original proofs" if args.home else "public data",
          "seconds", round(time.perf_counter()-start, 3))


if __name__ == "__main__":
    main()
