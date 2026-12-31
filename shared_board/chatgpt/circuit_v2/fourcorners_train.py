"""FOURCORNERS. Held replication of the 8,000-update endpoint on one CPU worker.

Use only a private, trusted, empty scratch directory outside any checkout.
Repeating the command verifies and resumes a previously complete save.
"""
import argparse
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fourcorners_cases as cases

LIMIT = 3 * 3600
DESIGN = "2d8f78848c429084934d1c8ef2e5913c7b2dc3ce780675fd6285d246a20ead91"
MASKS = "bfe0f749acbca5ac2b0306c9f8afa213bbbe5d355d9074e0072ecf109c175ec9"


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
        cfg.update(study="FOURCORNERS", steps=8000, all_designs=DESIGN, masks=MASKS,
                   design=cases.signature(cases.assignment(job[0])))
        for key in ("fourcorners_train", "fourcorners_cases", "rulepatchr_cases",
                    "rulepatch_cases",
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
