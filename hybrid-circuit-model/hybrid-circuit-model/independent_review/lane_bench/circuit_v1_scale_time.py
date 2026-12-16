"""circuit_v1_scale_time.py: time a practice update of v1.1's arm at sizes above eight million numbers.

Written by Claude (an AI assistant made by Anthropic), 16 December 2026. Its note: pass_marks_v1_scale_timing.txt
(NOTE 1 says why this script exists). It measures what training would cost. It trains no network to keep.

circuit_lang7.width_for looks for an arm's width between 16 and 512 cells a layer. An arm 512 wide trains about eight
million numbers, so circuit_v1_long.py, asked for more than that, builds an arm 512 wide and says so only in its
first line. This script is circuit_v1_long.py's own `run` command with that search's upper bound raised:

  - if an arm 512 wide trains at least the numbers asked, the old search is called and nothing is different;
  - otherwise the bound doubles from 512 until an arm that wide trains at least the numbers asked, and the same
    halving search runs between the last two bounds.

Nothing else is changed: the arm, its start, the text, the rates and the update are circuit_v1_long.py's. It takes
only a run with a tag and a stop, which saves no place and no network and makes no test at its end (a stop that is a
whole number of hundreds also makes circuit_v1_long.py's small look at questions, on eight readers).

  python -I -B -u circuit_v1_scale_time.py widths --arm CFB --world 4 --numbers 1000000,5000000,20000000
  python -I -B -u circuit_v1_scale_time.py run --set scale_time --arm CFB --seed 7 --lr 0.125 --own 0.00032 \
      --new 0.002 --numbers 20000000 --plan 56000x64x256 --tag time20m --stop 100 --world 4

`widths` builds each arm on the processor to count its numbers and prints the width the search gives for a picture
world's alphabet; it needs no card. Checked on a processor at 08:12 UTC on 16 December 2026: for picture world 4 it
prints 149 cells and 999,923 numbers for 1,000,000 asked, and 404 cells and 5,009,543 numbers for 5,000,000 asked,
which are the width and the numbers that circuit_v1_long.py's own runs of those sizes printed (pilot 5, run 3); a
run of 9,000,000 numbers asked builds an arm 560 wide and steps; a run without a tag is refused.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang3 as c3  # noqa: E402
import circuit_lang7 as c7  # noqa: E402
import circuit_v1_long as vl  # noqa: E402

OLD_TOP = 512                                                # circuit_lang7.width_for's upper bound
_old_width_for = c7.width_for
_counted = {}


def count(name, w):
    """The numbers an arm of this name and width trains (built on the processor, as circuit_lang7.width_for does)."""
    key = (name, w, c3.V)                                    # the alphabet's size is the picture world's
    if key not in _counted:
        _counted[key] = c7.LoopCascade(c3.V, w, 1, "cpu", *c7.PARTS[name]).trained()
    return _counted[key]


def width_for(name, target=None):
    """circuit_lang7.width_for, with its upper bound raised when the numbers asked need a wider arm than 512."""
    target = target or c3.TARGET
    if count(name, OLD_TOP) >= target:
        return _old_width_for(name, target)                  # the old search, called as it is
    lo, hi = OLD_TOP, 2 * OLD_TOP
    while count(name, hi) < target:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        md = (lo + hi) // 2
        lo, hi = (md, hi) if count(name, md) < target else (lo, md)
    return min((lo, hi), key=lambda w: abs(count(name, w) - target))


def value(flag):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv[:-1] else None


def main():
    cmd, arm = (sys.argv[1] if len(sys.argv) > 1 else ""), value("--arm")
    assert arm in c7.ARMS, f"--arm is one of {sorted(c7.ARMS)}: the arms whose width circuit_lang7.width_for finds"
    c7.width_for = width_for
    if cmd == "widths":
        vl.use_world(int(value("--world")))
        try:
            for t in (int(v) for v in value("--numbers").split(",")):
                vl.v1.point(t, 256)                          # as a run does: the world's text and alphabet
                w = width_for(arm, t)
                print(f"picture world {vl.WORLD}, {t:,} numbers asked: {w} cells a layer, {count(arm, w):,} trained "
                      "numbers", flush=True)
        finally:
            vl.v1.unpoint()
        return
    assert cmd == "run" and value("--tag") and value("--stop") and int(value("--stop")) <= 200, \
        "only `widths`, or a `run` with a tag and a stop of 200 updates at most: a timing run"
    vl.main()


if __name__ == "__main__":
    main()
