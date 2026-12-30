"""PAIRWIRE. Refit synthetic FLYSTITCH lanes and require exact public receipts.

No external tables or private model data. Provide an empty scratch parent outside Git.
"""
import argparse
import csv
from io import BytesIO
from pathlib import Path
import json
import shutil
import sys
import time

import torch

TOP = Path(__file__).resolve().parent
sys.path.insert(0, str(TOP))
import flystitch_run as original
from flystitch_run import lib, seal

ARMS = tuple((i, a) for i in (1, 2, 3) for a in ("slots", "tied"))
LENGTHS = (3, 12, 24, 48, 96)
ENV = "2.14.1+cpu"
START = time.monotonic()


def setup():
    assert __debug__ and sys.flags.isolated
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.__version__ != ENV:
        print("Comparing with archived", ENV, "under", torch.__version__, flush=True)


def folder(work):
    p = Path(work).resolve(strict=True)
    if not p.is_dir() or any((q / ".git").exists() for q in (p, *p.parents)):
        raise ValueError("Use a trusted local scratch directory outside Git")
    q = p / "v2pairwire30"
    assert q.resolve() == q and not q.is_symlink()
    return q


def guard(d):
    if time.monotonic() - START >= 7200:
        raise RuntimeError("Two-hour limit")
    if shutil.disk_usage(d.parent).free < 17 * 2**30:
        raise RuntimeError("Storage floor")
    if sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) > 128 * 2**20:
        raise RuntimeError("Scratch cap")


def reference(name, i, a, n=None):
    p = TOP / "metrics" / ("flystitch_" + name + "_001.csv")
    with p.open(encoding="utf8", newline="") as fh:
        rec, = [q for q in csv.DictReader(fh)
                if q["mode"] == "linked" and int(q["seed"]) == i and q["arm"] == a
                and (n is None or int(q["length"]) == n)]
    return rec


def check_trial(net, i, a, n, reverse):
    ans, _ = original.panel(net, n, reverse)
    r = reference("receipts", i, a, n)
    for k in ("tape", "choices", "evidence", "target"):
        if ans[k] != r[k]:
            raise ValueError((i, a, n, k, ans[k], r[k]))
    scores = reference("panels", i, a, n)
    assert ans["stats"][-1]["right"] == int(scores["answers"])
    return [n, r["tape"], r["choices"]]


def trained(d, i, a):
    fn = d / f"{i}_{a}.pt"
    assert fn.resolve() == fn and fn.stat().st_size < 1_000_000
    m = original.initial(None, a, i)
    m.load_state_dict(torch.load(fn, map_location="cpu", weights_only=True))
    assert reference("fits", i, a)["last"] == lib.digest(m)
    return m.eval()


def pack(jobs):
    return seal(bytes.fromhex("".join(jobs)))


def refit(d, i, a, reverse):
    guard(d)
    ref = reference("fits", i, a)
    assert ref["version"] == ENV and int(ref["width"]) == 7
    net = original.initial(None, a, i)
    assert lib.digest(net) == ref["first"] and net.n == int(ref["size"])
    opt = torch.optim.Adam(net.parameters(), lr=.01, foreach=False)
    log = []
    restart = BytesIO()
    for j in range(1, 513):
        log.append(original.step(net, opt, i, j, "linked"))
        if j == 100:
            with torch.no_grad():
                x, _, _, _ = original.deck.practice(i, 81479)
                state = net.flow(x[:23])[1][-1].clone()
                after = x[23:].clone()
                assert seal(*net.flow(after, state)) == ref["recovery"]
            torch.save(dict(after=after, carry=state, **lib.state(net, opt)), restart)
        if j % 64 == 0:
            guard(d)
    assert ref["last"] == lib.digest(net) == log[-1]["end"]
    assert ref["old"] == pack(row["original"] for row in log)
    assert ref["new"] == pack(row["new"] for row in log)
    restart.seek(0)
    checkpoint = torch.load(restart, map_location="cpu", weights_only=True)
    new = original.initial(None, a, i)
    op2 = torch.optim.Adam(new.parameters(), lr=.01, foreach=False)
    lib.install(new, op2, checkpoint)
    with torch.no_grad():
        assert seal(*new.flow(checkpoint["after"], checkpoint["carry"])) == ref["recovery"]
    for j in range(101, 111):
        assert original.step(new, op2, i, j, "linked") == log[j-1]
    net.eval()
    with torch.no_grad():
        receipts = [check_trial(net, i, a, n, reverse)
                    for n in (LENGTHS[::-1] if reverse else LENGTHS)]
    record = dict(seed=i, arm=a, complete=pack(row["end"] for row in log),
                  log=seal(json.dumps(log, sort_keys=True, allow_nan=False).encode("ascii")),
                  panels=sorted(receipts))
    target = d / f"{i}_{a}.pt"
    if not target.exists():
        assert not reverse
        with target.open("xb") as fh:
            torch.save(net.state_dict(), fh)
    assert lib.digest(trained(d, i, a)) == lib.digest(net)
    guard(d)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    setup()
    d = folder(args.work)
    guard(d)
    d.mkdir(exist_ok=True)
    print("Running", len(ARMS), "synthetic refits", "reverse", args.reverse, flush=True)
    for i, a in (ARMS[::-1] if args.reverse else ARMS):
        result = refit(d, i, a, args.reverse)
        path = d / f"{i}_{a}.json"
        assert path.resolve() == path
        if not path.exists():
            assert not args.reverse
            with path.open("x", encoding="utf8", newline="\n") as f:
                json.dump(result, f, sort_keys=True)
        assert json.loads(path.read_bytes()) == result
        print(i, a, result["log"], round(time.monotonic()-START, 3), flush=True)
    guard(d)


if __name__ == "__main__":
    main()
