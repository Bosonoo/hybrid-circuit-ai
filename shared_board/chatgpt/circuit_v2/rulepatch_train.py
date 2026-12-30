"""RULEPATCH. Reuse the exact FACTORTABLE optimizer, saves and restart test.

Run only on private, local, trusted scratch. No existing study file is changed.
"""
from pathlib import Path
import argparse
import importlib.util
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rulepatch_cases as cases

LIMIT = 10*3600
PANEL_HASHES = (
    "c7719cb61103a134e885c15deeca0aba4174f4b6cb456034fcd9033c52bfe63a",
    "e9ccba1260b36693943ce9ea52ee1a406d5424d3d30f8c92c9a13bbde7a770c4",
    "d548803681417191de021c5144c41d123ac219a3979cf4ab6bea875c7fab4b03",
)
DESIGNS = (
    "d37296dbef8bddc5cefb5eaded41b0084011858ae76a20adee6382afbd64fc63",
    "fc9ff965f61d700883bcd8265a66e278d0e9dbee4f25fcf09436249d8b82636c",
    "b79d0c9c8972d7c49aa03e618f560027a4b893c5dce8a74e46e77e36aa17e5db",
)


def engine():
    # Use a separate module namespace so ordinary FACTORTABLE imports still
    # point to the unmodified draws, script hashes, paths and cost limit.
    spec = importlib.util.spec_from_file_location("_rpengine", HERE/"factortable_train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.fc = cases
    original_make = module.make
    original_guard = module.guard

    def make(job):
        cfg, net, opt, xs, ys = original_make(job)
        for name in ("rulepatch_train", "rulepatch_cases"):
            cfg["scripts"][name] = cases.filehash(HERE/(name+".py"))
        cfg["study"] = "RULEPATCH"
        cfg["design"] = cases.signature(cases.assignment(job[0]))
        assert cfg["design"] == DESIGNS[cases.TABLES.index(job[0])]
        return cfg, net, opt, xs, ys

    def guard(root, spent, begin):
        elapsed = original_guard(root, spent, begin)
        if elapsed > LIMIT:
            raise RuntimeError("RULEPATCH ten hour training limit")
        return elapsed

    module.make = make
    module.guard = guard
    module.MAX_SECONDS = LIMIT
    module.MAX_STORED = 400*2**20
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("--to", choices=cases.TIMES, type=int, default=32000)
    args = ap.parse_args()
    tr = engine()
    tr.setup()
    root = tr.access(args.work/cases.PREFIX, True)
    start = time.monotonic()
    spent = tr.cost(root)
    tr.guard(root, spent, start)
    for target in cases.TIMES:
        if target > args.to:
            break
        for j, job in enumerate(cases.order()):
            if not j % 3:
                tr.cost(root)
            tr.run(root, job, target, spent, start)
        for job in cases.order():
            assert tr.file(root/cases.name(*job), target).with_suffix(".json").is_file()
        print("All fits through", target, round(tr.guard(root, spent, start), 2), flush=True)


if __name__ == "__main__":
    main()
