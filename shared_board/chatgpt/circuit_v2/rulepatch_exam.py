"""RULEPATCH. Post-cohort examination with two independent process orders.

Use exam, then reverse, then export. Existing records are verified, never
replaced. Use only the private trusted scratch area used during training.
"""
from pathlib import Path
import argparse
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
import rulepatch_cases as c
import rulepatch_train as training
import factortable_layout as grid
import factortable_exam as ex
import grover_run as base

LIMIT = 7200
MAX_BYTES = 250 * 2**20
PREFIX = "rulepatch_"


def records(path, job):
    return tuple(path/(c.name(*job)+ending) for ending in (".json", "_back.json"))


def verify(tr, root):
    """Require all saves, hash links, exact code and equal starts first."""
    spent = tr.cost(root)
    assert 0 < spent <= tr.MAX_SECONDS
    inits, inputs, labels, configs = {}, {}, {}, {}
    for job in c.order():
        table, seed, arm = job
        path = tr.access(root/c.name(*job))
        cfg = ex.read(path/"config.json")
        chain, _ = tr.chain(path)
        assert tuple(x["step"] for x in chain) == c.SAVES
        assert [x["step"] for x in chain if x["replay"]] == [2000]
        assert (cfg["table"], cfg["seed"], cfg["arm"]) == job
        assert cfg["study"] == "RULEPATCH" and cfg["parameters"] == 22144
        assert cfg["adamw_decay"] == (0 if arm.endswith("0") else .2)
        assert cfg["design"] == training.DESIGNS[c.TABLES.index(table)]
        assert cfg["init"] == chain[0]["model"] == inits.setdefault(seed, cfg["init"])
        assert cfg["inputs"] == inputs.setdefault(table, cfg["inputs"])
        assert cfg["labels"] == labels.setdefault((table, arm.rstrip("0")), cfg["labels"])
        assert cfg["scripts"] == configs.setdefault("scripts", cfg["scripts"])
        assert all(x["cfg"] == c.signature(cfg) for x in chain)
        for k, ref in cfg["scripts"].items():
            assert c.filehash(HERE/(k+".py")) == ref
        series = [r for x in chain for r in x["curve"]]
        assert [r["step"] for r in series] == list(range(0, 32001, 25))
        assert all(x["model"] == x["curve"][-1]["model"] for x in chain)
    assert len(set(inits.values())) == len(set(inputs.values())) == 3
    assert len(set(labels.values())) == 6
    for table, ref in zip(c.TABLES, training.PANEL_HASHES, strict=True):
        assert c.signature([c.decks(table, a, True) for a in c.ARMS]) == ref
    return spent


@torch.no_grad()
def answers(net, xs, ys, reverse):
    net.eval()
    natural = [base.assess(net, x, y, k) for x, y, k in
               zip(xs, ys, ("practice", "monitor", "reserved"), strict=True)]
    original = {k: v for row in natural for k, v in row.items()}
    monitor = xs[1]
    h = net(monitor[:, :2])[1]
    hidden = torch.cat((*h[0], *h[1]), dim=1)
    n = len(monitor)
    assert hidden.shape == (115, 128) and torch.isfinite(hidden).all()
    assert grid.code(ex.query(net, hidden).tolist()) == original["monitor_answers"]
    pairs = torch.cartesian_prod(torch.arange(n), torch.arange(n))
    replies = {}
    for key in (reversed(grid.fixed()) if reverse else grid.fixed()):
        a, b = ex.surgery(net, hidden, grid.fixed()[key], pairs, reverse)
        assert torch.equal(a.view(n, n), b.view(n, n).T)
        assert grid.code(a.view(n, n).diag().tolist()) == original["monitor_answers"]
        replies[key] = grid.packed(a.tolist())
    return dict(model=base.digest(net.state_dict()), natural=original,
                hidden=base.digest(hidden), letters=replies)


def exam(tr, root, job, reverse):
    table, _, arm = job
    path = tr.access(root/c.name(*job))
    cfg, net, opt, xs, ys = tr.make(job)
    assert ex.read(path/"config.json") == cfg
    # Restart checks in two fresh processes, independent of in-fit replay.
    tr.restore(path, 100, cfg, net, opt)
    resume = tr.ten(net, opt, xs, ys)
    assert resume == ex.read(tr.file(path, 2000).with_suffix(".json"))["replay"]
    inputs, target = tr.data(table, arm, final=True)
    steps = {}
    for j in (c.TIMES[::-1] if reverse else c.TIMES):
        receipt = tr.restore(path, j, cfg, net, opt)
        row = receipt["curve"][-1]
        assert row == tr.record(net, xs, ys, j, row["peak"], row["floor"])
        z = answers(net, inputs, target, reverse)
        assert z["model"] == row["model"] == receipt["model"]
        assert all(row[k] == value for k, value in z["natural"].items()
                   if not k.startswith("reserved"))
        steps[str(j)] = z
    return dict(steps=steps, cfg=c.signature(cfg), replay=resume)


def collect(tr, root, path, tick):
    tickets, runs, curves, letters, times = [], [], [], [], []
    for job in c.order():
        tick()
        front, back = map(ex.read, records(path, job))
        doc = front["doc"]
        assert c.signature(doc) == back["digest"]
        meta = dict(zip(("table", "seed", "arm"), job, strict=True))
        d = tr.access(root/c.name(*job))
        chain, _ = tr.chain(d)
        cfg = ex.read(d/"config.json")
        assert doc["cfg"] == c.signature(cfg) and chain[2]["replay"] == doc["replay"]
        times.append(dict(**meta, fit_s=round(sum(x["seconds"] for x in chain), 6),
                          front_s=round(front["seconds"], 6), back_s=round(back["seconds"], 6)))
        for item in chain:
            tickets.append(dict(**meta, step=item["step"], cfg=item["cfg"], model=item["model"],
                                state=item["state"], resume=item["replay"] or "na"))
            for row in item["curve"]:
                curves.append(dict(**meta, **{k: row[k] for k in (
                    "step", "practice", "monitor", "practice_ties", "monitor_ties",
                    "floor", "peak", "norm", "practice_nll", "monitor_nll")}))
        for step in c.TIMES:
            answer = doc["steps"][str(step)]
            assert answer["model"] == chain[c.SAVES.index(step)]["model"]
            issued = answer["natural"]
            for split, mask in grid.fixed().items():
                tags = dict(**meta, step=step, split=split)
                stripes = answer["letters"][split]
                runs.append(dict(**tags, mask=mask, model=answer["model"], hidden=answer["hidden"],
                                 practice=issued["practice_answers"], monitor=issued["monitor_answers"],
                                 reserved=issued["reserved_answers"], trace=issued["reserved_trace"],
                                 digest=c.signature(stripes)))
                for j, chars in enumerate(stripes):
                    letters.append(dict(**tags, stripe=j, choices=chars))
    return tickets, runs, curves, letters, times


def main():
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument("work", type=Path)
    par.add_argument("phase", choices=("exam", "reverse", "export"))
    par.add_argument("--write", action="store_true", help="initial archive only")
    par.add_argument("--elapsed", type=float, default=0., help="previous exam phase elapsed seconds")
    args = par.parse_args()
    assert __debug__ and 0 <= args.elapsed < LIMIT
    tr = training.engine()
    tr.setup()
    start = time.monotonic()
    root = tr.access(args.work/c.PREFIX)
    output = tr.access(root/"assess", True)

    def tick():
        assert shutil.disk_usage(output).free > tr.MIN_SPACE
        assert time.monotonic()-start+args.elapsed < LIMIT
        assert sum(f.stat().st_size for f in output.iterdir()) < MAX_BYTES

    tick()
    print("Fit seconds", verify(tr, root), flush=True)
    if args.phase == "export":
        tickets, runs, curves, letters, times = collect(tr, root, output, tick)
        for name, rows, per in [("tickets", tickets, 500), ("runs", runs, 300),
                                ("curves", curves, 3600), ("letters", letters, 1600)]:
            grid.save(PREFIX+name, rows, args.write, per=per)
        if args.write:
            grid.save(PREFIX+"times", times, True)
        for k in ("fit_s", "front_s", "back_s"):
            print(k, sum(q[k] for q in times))
    else:
        assert not args.write
        reverse = args.phase == "reverse"
        if reverse:
            assert all(records(output, j)[0].is_file() for j in c.order())
        for job in (reversed(c.order()) if reverse else c.order()):
            tick()
            front, back = records(output, job)
            if (back if reverse else front).exists():
                continue
            now = time.monotonic()
            doc = exam(tr, root, job, reverse)
            if reverse:
                assert ex.read(front)["doc"] == doc
                base.save(back, dict(seconds=time.monotonic()-now, digest=c.signature(doc)))
            else:
                base.save(front, dict(seconds=time.monotonic()-now, doc=doc))
            print(args.phase, *job, flush=True)
    tick()
    print("Elapsed", time.monotonic()-start)


if __name__ == "__main__":
    main()
