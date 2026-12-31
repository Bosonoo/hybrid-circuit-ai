"""Rebuild the anonymous class distances on synthetic FACTORTABLE parents."""
from pathlib import Path
from itertools import combinations
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorefield as f
import scorehull_extract as ex


def extract(parents, reverse, meter):
    out = {}
    for k, i in f.h.c.order(f.h.c.jobs(), reverse):
        meter()
        core = ex.train.parent(parents, k, i)
        assert not core.training and not core.embedding.weight.requires_grad
        e = ex.dyadic(core.embedding.weight[1:24].tolist())
        assert len(e) == 23 and all(len(v) == ex.cell.D for v in e)
        row = dict(table=k, seed=i)
        for a, b in combinations(range(23), 2):
            row[f"x{a}_{b}"] = sum((u-v)**2 for u, v in zip(e[a], e[b], strict=True))
        out[k, i] = row
    return [out[k] for k in sorted(out)]


if __name__ == "__main__":
    start = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parents", type=Path)
    cli.add_argument("--elapsed", type=int, default=0)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--reverse", action="store_true")
    group.add_argument("--write", action="store_true")
    a = cli.parse_args()
    assert __debug__ and sys.flags.isolated
    ex.tr.setup()
    clock = f.Clock(start, a.elapsed)
    f.output("edges", extract(a.parents, a.reverse, clock), a.write)
    print("SCOREFIELD classes", round(clock(), 2))
