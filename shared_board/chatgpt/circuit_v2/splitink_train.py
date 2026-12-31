"""SPLITINK. Fit only the extra field on the nine historical parents.

The trusted roots must be outside Git. Rebuilding the specified subset
in a clean directory is optional when the original files are available.
"""
from pathlib import Path
import argparse
import csv
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import splitink_cases as c
import factortable_train as ft
import writeback_train as tr
from splitink_cases import f
from writeback_train import base, cell

FIT = 10800
EXAM = 3600


def known():
    data = {}
    for p in sorted((HERE/"metrics").glob("factortable_runs_*.csv")):
        with p.open(encoding="utf8", newline="") as stream:
            for r in csv.DictReader(stream):
                if r["arm"] == "rule" and r["step"] == "32000" and r["split"] == "physical":
                    k, i = int(r["table"]), f.STARTS.index(int(r["seed"]))+1
                    assert (k, i) not in data
                    data[k, i] = r["model"]
    assert set(data) == set(c.jobs())
    return data


def parent(parents, k, i):
    assert (k, i) in c.jobs()
    job = k, f.STARTS[i-1], "rule"
    d = ft.access(parents/f.PREFIX/f.name(*job))
    cfg, core, opt, x, y = ft.make(job)
    assert base.read(ft.access(d/"config.json", directory=False)) == cfg
    docs, _ = ft.chain(d)
    assert tuple(r["step"] for r in docs) == f.SAVES
    assert all(r["cfg"] == f.signature(cfg) for r in docs)
    ft.restore(d, 100, cfg, core, opt)
    assert ft.ten(core, opt, x, y) == docs[2]["replay"]
    doc = ft.restore(d, 32000, cfg, core, opt)
    assert doc == docs[-1]
    assert doc["model"] == known()[k, i] == base.digest(core.state_dict())
    return freeze(core)


def freeze(core):
    # ft.ten leaves ephemeral gradients from step 110. Restoring a state
    # dictionary restores weights and optimizer state but not .grad.
    prior = base.digest(core.state_dict())
    core.zero_grad(set_to_none=True)
    core.requires_grad_(False).eval()
    assert all(p.grad is None and not p.requires_grad for p in core.parameters())
    assert base.digest(core.state_dict()) == prior
    return core


def settings(core, pen, k, i, arm):
    more = {name: f.filehash(HERE/(name+".py")) for name in
            ("splitink_cases", "splitink_train", "factortable_train", "factortable_cases")}
    return dict(parent=base.digest(core.state_dict()), opening=base.digest(pen.state_dict()),
                table=k, start=f.STARTS[i-1], seed=i, arm=arm, lessons=f.signature(c.draw(k, i)),
                splitink=more, **tr.version())


def trials(root, k, i, arm):
    assert arm in c.ARMS and (k, i) in c.jobs()
    return root/f"{k}_{i}_{arm}"


def fit(d, core, k, i, arm, watch):
    before = time.monotonic()
    d.mkdir()
    pen, opt = tr.startpoint(i, core)
    cfg = settings(core, pen, k, i, arm)
    rows, tape, grads = [], [], []
    for j, (data, batch) in enumerate(c.schedule(k, i, arm), 1):
        stats, norms = tr.stage(core, pen, opt, data, j)
        rows.append(stats)
        if norms is not None:
            grads.append(norms)
        if j in range(100, 111) or j == 4096:
            proof = tr.fingerprint(j, pen, opt, batch, stats)
            tape.append(proof)
            if j in (100, 4096):
                tr.save(d/f"step{j}.pt", cfg, pen, opt, proof)
        if j % 256 == 0:
            watch()
    assert j == 4096 and len(tape) == 12
    assert base.digest(core.state_dict()) == cfg["parent"] == known()[k, i]
    result = dict(config=cfg, trace=tape, rows=rows, gradients=grads)
    base.save(d/"fit.json", dict(proof=result, seconds=time.monotonic()-before))


def restore(d, core, k, i, arm, check=False):
    pen, opt = tr.startpoint(i, core)
    cfg = settings(core, pen, k, i, arm)
    truth = base.read(d/"fit.json")["proof"]
    assert cfg == truth["config"] and len(truth["rows"]) == 4096
    tape = truth["trace"]
    assert len(tape) == 12
    if check:
        assert tr.load(d/"step100.pt", cfg, pen, opt, 100) == tape[0]
        for j, (data, batch) in enumerate(c.schedule(k, i, arm), 1):
            if j == 100:
                assert batch == tape[0]["batch"]
            if j > 100:
                stats, _ = tr.stage(core, pen, opt, data, j)
                assert tr.fingerprint(j, pen, opt, batch, stats) == tape[j-100]
                assert list(stats) == truth["rows"][j-1]
            if j == 110:
                break
        assert j == 110
    assert tr.load(d/"step4096.pt", cfg, pen, opt, 4096) == tape[-1]
    assert base.digest(core.state_dict()) == cfg["parent"]
    rec = dict(fit=f.signature(truth), steps=f.signature(tape[1:-1]),
               final=base.digest(pen.state_dict()))
    if check:
        base.save(d/"check.json", rec)
    else:
        assert base.read(d/"check.json") == rec
    return pen.eval()


def directory(work, create=False):
    return ft.access(ft.access(work)/c.PREFIX, create)


def main():
    begin = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parents", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("phase", choices=["parents", "verify", "fit", "check"])
    p.add_argument("--elapsed", type=int, default=0)
    a = p.parse_args()
    assert a.elapsed >= 0
    tr.setup()
    parents = ft.access(a.parents)
    if a.phase == "parents":
        # Optional public rebuild of the nine rule parents only.
        root = ft.access(parents/f.PREFIX, True)
        assert not any(root.iterdir())
        for target in (8000, 32000):
            for k, i in c.jobs():
                ft.run(root, (k, f.STARTS[i-1], "rule"), target, 0., begin)
        for k, i in c.jobs():
            parent(parents, k, i)
        return
    if a.phase == "verify":
        for k, i in c.jobs():
            print("parent", k, i, base.digest(parent(parents, k, i).state_dict())[:16])
        return
    root = directory(a.work, a.phase == "fit")
    if a.phase == "fit":
        assert not any(root.iterdir())
    else:
        assert not (root/"check.json").exists()
        ref = base.read(root/"fit.json")
        assert ref["clock"] <= a.elapsed

    def watch():
        return tr.check(root, begin, a.elapsed, FIT)

    hashes = {}
    for k, i in c.jobs():
        watch()
        core = parent(parents, k, i)
        openings = set()
        for arm in c.ARMS:
            d = trials(root, k, i, arm)
            if a.phase == "fit":
                fit(d, core, k, i, arm, watch)
            else:
                restore(d, core, k, i, arm, True)
            item = base.read(d/"fit.json")["proof"]
            hashes[d.name] = f.signature(item)
            openings.add(item["config"]["opening"])
            print(a.phase, d.name, hashes[d.name][:16], round(watch(), 2), flush=True)
        assert len(openings) == 1
    if a.phase == "check":
        assert ref["hashes"] == hashes
    base.save(root/(a.phase+".json"), dict(clock=watch(), hashes=hashes))


if __name__ == "__main__":
    main()
