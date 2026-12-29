"""Optional faster PROSCENIUM execution. Reuse repeated *source* digests inside one call.

Run from the study directory in a single worker instead of proscenium_run.py.
Use the original for an independent traversal. No persistent cache. No interception of
data, snapshots, weights, model calls, results or checksums on any of those objects.
Only the ten explicitly named, argument-free source inventories can be shared within
one scan. Rebuild from disk on each visit and again with the ordinary traversal at exit.
"""
import argparse
from contextlib import ExitStack
from functools import cache
from pathlib import Path
import sys
from threading import active_count
from time import monotonic
from unittest.mock import patch

NODES = (
    "sparekey_live", "ballotbox_live", "fairlead_fit", "switchplate_fit",
    "workorder_train", "pilothouse_pack", "sailloft_run", "foundry_train",
    "archwayr_fit", "ballotbox_fit",
)


def grouped(scan, modules):
    """One traversal only. Even an exception must undo every substitution."""
    if active_count() != 1:
        raise RuntimeError("Run in a dedicated process, without other Python threads")
    with ExitStack() as stack:
        for module in modules:
            stack.enter_context(patch.object(module, "code", cache(module.code)))
        return scan()


def exercise(script, modules, task):
    start = monotonic()
    reference = script.code()
    direct = monotonic() - start
    ungrouped = script.code
    elapsed = 0.
    calls = 0

    def current():
        nonlocal calls, elapsed
        t = monotonic()
        result = grouped(ungrouped, modules)
        elapsed += monotonic() - t
        calls += 1
        if result != reference:
            raise RuntimeError("Source inventory changed during an exam")
        return result

    current()
    print("Inventory seconds for first full and grouped scans", round(direct, 4), round(elapsed, 4), flush=True)
    with patch.object(script, "code", current):
        task()
    if script.code() != reference:
        raise RuntimeError("Source inventory changed before final verification")
    print("Verified full inventory again after", calls, "scans, grouped seconds", round(elapsed, 4))


def main():
    if not __debug__:
        raise RuntimeError("Keep all study assertions enabled")
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import proscenium_run as script
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("inlet", type=Path)
    parser.add_argument("phase", choices=("bench", *script.PHASES))
    parser.add_argument("seed", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    script.setup()
    modules = [sys.modules[name] for name in NODES]
    for m in modules:
        if Path(m.__file__).resolve() != here / (m.__name__ + ".py"):
            raise RuntimeError("Unexpected source path")

    def task():
        if args.phase == "bench":
            script.code()
            return
        if args.inlet.resolve() != (args.home / "v2inlet27").resolve():
            raise ValueError("Check the inlet root")
        script.start(args.home, args.seed, args.phase)

    exercise(script, modules, task)


if __name__ == "__main__":
    main()
