"""Regenerate SCORECONE inequalities from the frozen SPLITINK procedure."""
from pathlib import Path
import argparse
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch
import splitink_exam as ex
import splitink_count as public
from splitink_exam import train, base, f, tr, cell, c
from scorecone_math import primitive
from scorecone_count import Clock, variables, table


def difference(values, target, rival):
    """Exact integer ray. Inputs are finite binary32 values stored in doubles."""
    a = [v[target].as_integer_ratio() for v in values]
    b = [v[rival].as_integer_ratio() for v in values]
    scale = max(q for _, q in a+b)
    assert all(scale % q == 0 for _, q in a+b)
    return primitive([u*(scale//d)-v*(scale//e)
                      for (u, d), (v, e) in zip(a, b, strict=True)])


def normals(z, cards, tag, reverse):
    """Score differences only. No fitting or gradient evaluation."""
    scores = z.flip(2) if reverse else z
    assert tuple(scores.shape) == (10, 3, len(cards), 23)
    scores = scores[[0, 1, 4]].permute(2, 1, 0, 3).tolist()
    out = {}
    for j in c.order(range(len(cards)), reverse):
        for q in c.order(range(3), reverse):
            best = cards[j if q == 1 else j ^ 1][-1]
            rivals = [d for d in range(23) if d != best]
            margins = [int(x) for rival in rivals
                       for x in difference(scores[j][q], best, rival)]
            row = dict(**tag, j=j, q=q, target=best)
            row.update(zip(variables(), margins, strict=True))
            out[j, q] = row
    return [out[i] for i in sorted(out)]


@torch.no_grad()
def score(parents, work, reverse, watch):
    root = train.directory(work)
    known = base.read(root/"check.json")
    assert known["hashes"] == base.read(root/"fit.json")["hashes"]
    assert len(known["hashes"]) == 18
    records = public.r.rows("runs", "splitink")
    reports = {(int(r["table"]), int(r["seed"]), r["arm"], r["panel"]): r for r in records}
    assert len(reports) == len(records) == 54
    groups = {}
    for k, i in c.order(c.jobs(), reverse):
        # The trusted loader reproduces ten *training* updates on a
        # temporary copy before restoring the frozen 32,000 endpoint.
        with torch.enable_grad():
            core = train.parent(parents, k, i)
        assert not torch.is_grad_enabled() and not core.training
        assert all(x.grad is None and not x.requires_grad for x in core.parameters())
        for a in c.order(c.MODELS, reverse):
            if a == "null":
                pen = cell.model(core, i).eval()
            else:
                d = train.trials(root, k, i, a)
                pen = train.restore(d, core, k, i, a)
                assert known["hashes"][f"{k}_{i}_{a}"] == base.read(d/"check.json")["fit"]
            for p in c.order(c.PANELS, reverse):
                watch()
                key = (k, i, a, p)
                old = reports.pop(key)
                assert old["writer"] == base.digest(pen.state_dict())
                assert old["version"] == f.signature(ex.version())
                cards = c.questions(k, p)
                answers = ex.collect(core, pen, *ex.inputs(c.order(cards, reverse)),
                                     reverse, a == "null", watch)
                stats = ex.score(cards, answers, reverse)
                assert old["logits"] == stats["logits"]
                assert old["items"] == f.signature(stats["items"])
                assert old["writer"] == base.digest(pen.state_dict())
                assert train.known()[k, i] == base.digest(core.state_dict())
                tag = dict(table=k, seed=i, arm=a, panel=p)
                groups[key] = normals(answers[3], cards, tag, reverse)
        print("Checks", k, i, len(groups), round(watch(), 2), flush=True)
    assert not reports and len(groups) == 54
    return [x for key in sorted(groups) for x in groups[key]]


def main():
    start = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parents", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--elapsed", type=int, default=0)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--reverse", action="store_true")
    a = cli.parse_args()
    assert __debug__ and sys.flags.isolated and not (a.write and a.reverse)
    tr.setup()
    watch = Clock(start, a.elapsed)
    rows = score(a.parents, a.work, a.reverse, watch)
    assert len(rows) == 25434
    table("normals", rows, 830, a.write)
    print("SCORECONE", len(rows), "sets of 22 comparisons", round(watch(), 2), flush=True)


if __name__ == "__main__":
    main()
