"""Reachability and maximal shared coverage from public SPLITINK contrasts.

Default checks published certificates and re-solves all optima. --reverse
changes traversal and solutions, checking the original witnesses and every
count. --certificates verifies the provided free per-pair certificates and
all shared lower bounds, without computing shared optimality.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import io
import os
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorecone_math as m
import splitink_count as s
from splitink_count import r, c


MODES = ("equal", "separate", "free")
RAY = (-1, 1, 1)
SCOPES = ("ordinary", "double", "lost")
FIELDS = tuple("r"+str(j)+p for j in range(22) for p in ("a", "b", "c"))


class Clock:
    def __init__(self, origin, earlier):
        self.start = origin
        self.elapsed = earlier
        self.saved = 0
        assert earlier >= 0
        self()

    def __call__(self):
        now = time.monotonic()
        elapsed = now-self.start+self.elapsed
        if elapsed >= 14400:
            raise RuntimeError("SCORECONE cost limit")
        if now >= self.saved:
            assert shutil.disk_usage(r.ROOT).free > 17*2**30
            assert sum(f.stat().st_size for f in r.ROOT.glob("scorecone_*.csv")) < 400*2**20
            self.saved = now+2
        return elapsed


def priority():
    if os.name == "nt":
        import ctypes
        w = ctypes.WinDLL("kernel32", use_last_error=True)
        w.GetCurrentProcess.restype = ctypes.c_void_p
        w.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
        if not w.SetPriorityClass(w.GetCurrentProcess(), 0x4000):
            raise ctypes.WinError(ctypes.get_last_error())
    elif os.name == "posix":
        os.nice(5)


def variables():
    return FIELDS


def table(key, data, size, write):
    dest = []
    for j, begin in enumerate(range(0, len(data), size), 1):
        out = io.StringIO()
        w = csv.DictWriter(out, list(data[0]), lineterminator="\n")
        w.writeheader()
        for row in data[begin:begin+size]:
            assert list(row) == list(data[0])
            w.writerow(row)
        buf = out.getvalue().encode("ascii")
        assert 0 < len(buf) < 900_000
        path = r.ROOT/f"scorecone_{key}_{j:03d}.csv"
        if write and not path.exists():
            with path.open("xb") as f:
                f.write(buf)
        assert path.read_bytes().replace(b"\r\n", b"\n") == buf, path.name
        dest.append(path)
    assert dest and dest == sorted(r.ROOT.glob(f"scorecone_{key}_???.csv"))


def site(d):
    return int(d["table"]), int(d["seed"]), d["arm"], d["panel"]


def cohorts():
    blocks = defaultdict(dict)
    paths = sorted(r.ROOT.glob("scorecone_normals_???.csv"))
    assert len(paths) == 31
    for i, path in enumerate(paths, 1):
        assert path.name == f"scorecone_normals_{i:03d}.csv"
        with path.open(encoding="ascii", newline="") as f:
            rows = csv.DictReader(f)
            assert rows.fieldnames == ["table", "seed", "arm", "panel", "j", "q", "target", *FIELDS]
            for line in rows:
                k, i, a, panel = tag = site(line)
                j, q = int(line["j"]), int(line["q"])
                dest = blocks[tag]
                assert (j, q) not in dest and q in range(3)
                cards = c.questions(k, panel)
                assert int(line["target"]) == cards[j if q == 1 else j ^ 1][-1]
                z = [int(line[name]) for name in FIELDS]
                planes = [tuple(z[l:l+3]) for l in range(0, 66, 3)]
                assert all(m.primitive(row) == row for row in planes)
                if a == "null":
                    assert all(r0 == r4 for r0, _, r4 in planes)
                dest[j, q] = planes
    assert sum(map(len, blocks.values())) == 25434
    return blocks


def archived(name, extra):
    out = {}
    for row in r.rows(name, "scorecone"):
        key = (*site(row), *(row[f] for f in extra))
        assert key not in out
        out[key] = row
    return out


def certify(possible, obj):
    v = obj if possible else (0, 0, 0)
    rec = dict(ok=int(possible), x=v[0], y=v[1], z=v[2])
    for k in range(4):
        i, t = (-1, 0) if possible or k >= len(obj) else obj[k]
        rec["index"+str(k)] = i
        rec["weight"+str(k)] = t
    return rec


def unpack(row):
    ok = int(row["ok"])
    assert ok in (0, 1)
    if ok:
        obj = tuple(int(row[k]) for k in "xyz")
    else:
        obj = tuple((int(row["index"+str(k)]), int(row["weight"+str(k)]))
                    for k in range(4) if int(row["index"+str(k)]) >= 0)
    assert all(str(x) == row[k] for k, x in certify(ok, obj).items())
    return bool(ok), obj


def signed(rows, reverse):
    forward = rows[::-1] if reverse else rows
    ok, cert = m.separator(forward)
    if not ok and reverse:
        cert = tuple((len(rows)-1-i, t) for i, t in cert)
    m.verify_separator(rows, ok, cert)
    return ok, cert


def tests(block, index):
    # Six sets of 22, then only the references, then all together.
    rows = [block[h, q] for h in (2*index, 2*index+1) for q in range(3)]
    return rows + [rows[0]+rows[3], [r for question in rows for r in question]]


def positive(rows, w):
    return all(m.pair(x, w) > 0 for x in rows)


def allocations(key, index, rows, archive, reverse, quick):
    answers, proofs = [], []
    for j, vectors in enumerate(rows):
        if archive is not None:
            known = archive.pop((*key, str(index), str(j)))
            claim, why = unpack(known)
            m.verify_separator(vectors, claim, why)
            if quick:
                answers.append((None, None, claim))
                continue
        ok, cert = signed(vectors, reverse)
        if archive is not None:
            assert ok == claim
        flags = m.reach(vectors[::-1] if reverse else vectors)
        assert flags[-1] == ok
        answers.append(flags)
        proofs.append((j, ok, cert))
    return answers, proofs


def direct_tests(index, choices, cards, questions):
    targets = [[cards[j ^ 1][-1], cards[j][-1], cards[j ^ 1][-1]]
               for j in (2*index, 2*index+1)]
    for layer, direction in ((0, m.X), (1, m.Y), (4, m.Z), (8, RAY)):
        for pos in range(6):
            a, q = divmod(pos, 3)
            y = choices[index*2+a][2][layer][q]
            if y == targets[a][q]:
                assert positive(questions[pos], direction)
            elif y != -1:
                assert not positive(questions[pos], direction)


def check_best(record, tests_for_pairs, mode):
    n = int(record["best"])
    w = tuple(int(record[name]) for name in "xyz")
    assert int(record["n"]) == len(tests_for_pairs)
    if n:
        assert m.admissible(w, mode)
    else:
        assert not any(w)
    assert n == sum(positive(v, w) for v in tests_for_pairs.values())
    return n


def evaluate(key, inputs, data, dest, prior, reverse, quick):
    k, i, a, p = key
    cards = c.questions(k, p)
    n = len(cards)//2
    tag = dict(table=k, seed=i, arm=a, panel=p)
    ordinary, masks, _ = s.criteria(cards, data)
    o = {j for j in range(n) if ordinary["complete"][j]}
    met = {j for j in o if masks[5]["joint"][j]}
    lost = {j for j in met if not masks[8]["joint"][j]}
    assert len(inputs) == 6*n
    groups, all_tests, flags = (o, met, lost), {}, {}
    for j in c.order(range(n), reverse):
        v = tests(inputs, j)
        direct_tests(j, data, cards, v)
        all_tests[j] = v[-1]
        flags[j], proofs = allocations(key, j, v, prior.get("proof"), reverse, quick)
        if quick:
            continue
        for nest, ok, cert in proofs:
            dest["proof"].append(dict(**tag, pair=j, slot=nest, **certify(ok, cert)))
        for z, mode in enumerate(MODES):
            bits = [int(x[z]) for x in flags[j]]
            assert bits[7] <= min(bits[:7]) and bits[6] <= min(bits[0], bits[3])
            dest["possible"].append(
                dict(**tag, pair=j, mode=mode, ordinary=int(j in o), double=int(j in met),
                     lost=int(j in lost), raw=int(positive(v[7], RAY)),
                     **{"q"+str(l): val for l, val in enumerate(bits[:6])},
                     references=bits[6], joint=bits[7]))
    for scope, ids in zip(SCOPES, groups, strict=True):
        selected = {j: (all_tests[j][::-1] if reverse else all_tests[j])
                    for j in c.order(sorted(ids), reverse)}
        previous = 0
        free = sum(flags[j][7][2] for j in ids)
        for z, mode in enumerate(MODES):
            if "best" in prior:
                old = prior["best"].pop((*key, scope, mode))
                certified = check_best(old, selected, mode)
                assert previous <= certified <= free
                previous = certified
                if quick:
                    if mode == "free":
                        assert free == int(old["local"])
                    continue
            local, covered, w = m.best(selected, mode, reverse)
            assert local == {j for j in ids if flags[j][7][z]}
            assert covered <= local
            if "best" in prior:
                assert certified == len(covered)
            else:
                assert previous <= len(covered)
                previous = len(covered)
            ray_count = sum(positive(v, RAY) for v in selected.values())
            assert ray_count <= len(covered)
            ref1 = sum(flags[j][0][z] and flags[j][3][z] for j in ids)
            name1 = sum(all(flags[j][l][z] for l in (1, 2, 4, 5)) for j in ids)
            ref2 = sum(flags[j][6][z] for j in ids)
            alone = sum(all(t[z] for t in flags[j][:6]) for j in ids)
            assert len(local) <= min(alone, ref2) and alone <= min(ref1, name1)
            assert ref2 <= ref1
            values = dict(**tag, scope=scope, mode=mode, n=len(ids),
                          A=sum(masks[8]["joint"][j] for j in ids), exact=ray_count,
                          ref1=ref1, refs=ref2, explicit=name1, single=alone,
                          local=len(local), best=len(covered))
            if "best" in prior:
                assert all(str(x) == old[k] for k, x in values.items())
            x, y, t = w if w else (0, 0, 0)
            dest["best"].append(dict(**values, x=x, y=y, z=t))
    if not quick:
        assert all(flags[j][7][0] or not positive(all_tests[j], RAY) for j in range(n))


def run(write, reverse, quick, watch):
    all_inputs = cohorts()
    data = s.items(r.rows("items", "splitink"))
    assert set(all_inputs) == set(data) and len(data) == 54
    prior = {} if write else {
        "proof": archived("proof", ("pair", "slot")), "best": archived("best", ("scope", "mode"))}
    dest = defaultdict(list)
    for j, key in enumerate(c.order(sorted(data), reverse)):
        evaluate(key, all_inputs[key], data[key], dest, prior, reverse, quick)
        if j % 6 == 5:
            print("Groups", j+1, round(watch(), 1), flush=True)
    assert not any(prior.values())
    if quick:
        assert not dest
        return
    assert len(dest["proof"]) == 33912 and len(dest["possible"]) == 12717 and len(dest["best"]) == 486
    if write:
        table("proof", dest["proof"], 3000, True)
        table("best", dest["best"], 500, True)
    dest["possible"].sort(key=lambda x: (*site(x), x["pair"], x["mode"]))
    table("possible", dest["possible"], 4000, write)
    for row in dest["best"]:
        if row["arm"] == "vary" and row["panel"] == "onward" and row["scope"] == "double":
            print(*[row[k] for k in ("table", "seed", "mode", "n", "A", "single", "local", "best")])


if __name__ == "__main__":
    origin = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--elapsed", type=int, default=0)
    group = cli.add_mutually_exclusive_group()
    for option in ("write", "reverse", "certificates"):
        group.add_argument("--"+option, action="store_true")
    args = cli.parse_args()
    assert __debug__ and sys.flags.isolated
    priority()
    clock = Clock(origin, args.elapsed)
    run(args.write, args.reverse, args.certificates, clock)
    print("SCORECONE", round(clock(), 2), "verified")
