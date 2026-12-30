"""Evaluate 115 x 115 unsupervised donors after FACTORTABLE, then export."""
from pathlib import Path
import argparse
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
import factortable_cases as fc
import factortable_exam as ex
import factortable_layout as gl
import factortable_train as tr
import grover_run as base

LIMIT = 2*3600
BYTES = 250*2**20
SPLITS = ("physical", "random")
STEPS = (8000, 32000)


@torch.no_grad()
def evaluate(net, xs, stamp, reverse=False):
    net.eval()
    original = [gl.code(ex.classify(net(x)[0]).tolist()) for x in xs]
    assert original == stamp["natural"]
    monitor = xs[1]
    pair = net(monitor[:, :2])[1]
    hidden = torch.cat((*pair[0], *pair[1]), dim=1)
    n = len(hidden)
    assert hidden.shape == (115, 128)
    assert gl.code(ex.query(net, hidden).tolist()) == original[1]
    order = torch.cartesian_prod(torch.arange(n), torch.arange(n))
    replies = {}
    for split in (SPLITS[::-1] if reverse else SPLITS):
        bits = gl.fixed()[split]
        assert stamp["splits"][split]["bits"] == bits
        a, b = ex.surgery(net, hidden, bits, order, reverse)
        assert torch.equal(a.reshape(n, n), b.reshape(n, n).T)
        assert gl.code(a.reshape(n, n).diag().tolist()) == original[1]
        replies[split] = gl.packed(a.tolist())
    return dict(hidden=base.digest(hidden), replies=replies, natural=original,
                model=stamp["model"], reference=fc.signature(stamp))


def measure(root, job, reverse):
    doc, _, _ = ex.comparison(root/"assess", job)
    d = tr.access(root/fc.name(*job))
    cfg, net, opt, xs, ys = tr.make(job)
    assert cfg == ex.read(d/"config.json")
    all_x, _ = tr.data(job[0], job[2], final=True)
    output = {}
    for t in (STEPS[::-1] if reverse else STEPS):
        log = tr.restore(d, t, cfg, net, opt)
        row = log["curve"][-1]
        stamp = doc["steps"][str(t)]
        assert stamp["model"] == row["model"] == base.digest(net.state_dict())
        output[str(t)] = evaluate(net, all_x, stamp, reverse)
    return output


def results(work, write):
    runs, parts, costs = [], [], []
    prior = {(int(r["table"]), int(r["seed"]), r["arm"], int(r["step"]), r["split"]): r
             for r in gl.load("runs")}
    for job in fc.order():
        doc, front, back = ex.comparison(work, job)
        parent = dict(zip(("table", "seed", "arm"), job, strict=True))
        costs.append(dict(**parent, front_s=round(front, 6), back_s=round(back, 6)))
        for t in STEPS:
            rec = doc[str(t)]
            for split in SPLITS:
                base_run = prior[job+(t, split)]
                assert rec["model"] == base_run["model"]
                assert rec["natural"] == [base_run[k] for k in ("practice", "monitor", "reserved")]
                letters = rec["replies"][split]
                meta = dict(**parent, step=t, split=split)
                runs.append(dict(**meta, model=rec["model"], reference=rec["reference"],
                                 hidden=rec["hidden"], digest=fc.signature(letters)))
                for j, text in enumerate(letters):
                    parts.append(dict(**meta, stripe=j, choices=text))
    gl.save("trans_runs", runs, write)
    gl.save("trans_letters", parts, write)
    if write:
        gl.save("trans_times", costs, True)
    print("Run seconds", sum(x["front_s"]+x["back_s"] for x in costs))


def main():
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument("work", type=Path)
    par.add_argument("phase", choices=("exam", "reverse", "export"))
    par.add_argument("--write", action="store_true")
    args = par.parse_args()
    tr.setup()
    start = time.monotonic()
    root = tr.access(args.work/fc.PREFIX)
    ex.verify_cohort(root)
    assert all(p.is_file() for job in fc.order() for p in ex.passfiles(root/"assess", job))
    work = tr.access(args.work/"v2transversal30", True)
    used = ex.time_used(work)

    def guard():
        assert shutil.disk_usage(work).free > tr.MIN_SPACE
        assert sum(p.stat().st_size for p in work.iterdir()) < BYTES
        assert used + time.monotonic()-start < LIMIT

    guard()
    if args.phase == "export":
        results(work, args.write)
    else:
        assert not args.write
        reverse = args.phase == "reverse"
        for job in (fc.order()[::-1] if reverse else fc.order()):
            guard()
            f, b = ex.passfiles(work, job)
            if (b if reverse else f).exists():
                continue
            if reverse:
                assert f.exists()
            now = time.monotonic()
            answer = measure(root, job, reverse)
            if reverse:
                assert answer == ex.read(f)["doc"]
                base.save(b, dict(seconds=time.monotonic()-now, digest=fc.signature(answer)))
            else:
                base.save(f, dict(seconds=time.monotonic()-now, doc=answer))
            print(args.phase, *job, flush=True)
    guard()
    print("Elapsed", time.monotonic()-start)


if __name__ == "__main__":
    main()
