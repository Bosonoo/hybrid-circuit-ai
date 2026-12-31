"""RULEPATCHR. Held replication of the 8,000-update endpoint on one CPU worker.

Use only a private, trusted, empty scratch directory outside any checkout.
Repeating the command verifies and resumes a previously complete save.
"""
import argparse
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rulepatchr_cases as cases

LIMIT = 3 * 3600
DESIGN = "8878e1410041e7d30ac2c21fdc3ef66b78e5ae4a0f04155624059e97738dec7d"
MASKS = "9f12ee3cbc7ec6ff1663d8187883aae9fe1a19ac2fae78b33221e25da618e05a"


def freeze():
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert cases.signature(cases.design()) == DESIGN
    assert cases.signature(cases.principal_masks()) == MASKS
    assert cases.SAVES == (0, 100, 2000, 4000, 6000, 8000)


def engine():
    freeze()
    module = cases.private("factortable_train")
    module.fc = cases
    original_make = module.make

    def make(job):
        cfg, net, opt, xs, ys = original_make(job)
        cfg.update(study="RULEPATCHR", steps=8000, all_designs=DESIGN, masks=MASKS,
                   design=cases.signature(cases.assignment(job[0])))
        for key in ("rulepatchr_train", "rulepatchr_cases", "rulepatch_cases",
                    "factortable_layout"):
            cfg["scripts"][key] = cases.filehash(HERE / (key + ".py"))
        return cfg, net, opt, xs, ys

    def guard(root, before, start):
        seconds = before + time.monotonic() - start
        if seconds > LIMIT:
            raise RuntimeError("three-hour limit")
        if module.shutil.disk_usage(root).free <= module.MIN_SPACE:
            raise RuntimeError("17 GiB free-space safeguard")
        return seconds

    module.make = make
    module.guard = guard
    module.MAX_SECONDS = LIMIT
    module.MAX_STORED = 220 * 2**20
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    args = ap.parse_args()
    start = time.monotonic()
    tr = engine()
    tr.setup()
    root = tr.access(args.work / cases.PREFIX, True)
    spent = tr.cost(root)
    tr.guard(root, spent, start)
    for job in cases.order():
        tr.run(root, job, 8000, spent, start)
        tr.cost(root)
        tr.guard(root, spent, start)
    for job in cases.order():
        docs, _ = tr.chain(root / cases.name(*job))
        assert tuple(v["step"] for v in docs) == cases.SAVES
    print("All 36 fits through 8000", round(tr.guard(root, spent, start), 3))


if __name__ == "__main__":
    main()
