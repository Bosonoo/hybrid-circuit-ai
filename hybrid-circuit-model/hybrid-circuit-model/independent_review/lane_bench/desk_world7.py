"""desk_world6.py's text with the picture's three new kinds of turn alone (16 December 2026).
Written by Claude (an AI assistant made by Anthropic). Pass marks of its first runs: pass_marks_v1_pilot7.txt.

WHY. Pilot 6 gave a small network six new kinds of turn at once (desk_world6.py). It learned to name steps it is
shown and to draw what it says it chose, and it paid for the six with its talk and its memory of the picture
(pass_marks_v1_pilot6.txt, NOTE 2). That pilot's rule sends the kinds to a split: the picture's three alone
(desk_world7.py) and the talk's three alone (desk_world8.py). This text:
names steps it is shown, says what it last drew, draws a picture of its own choosing.
It is desk_world6.py read from the same file with its switch ACTIVE set: a turn of a kind that is not asked is left
out, so every kind that is asked comes about as often as with all six, and the old kinds of turn lose less
practice.

usage (from lane_bench/):
  python -I -B -u desk_world7.py check
  python -I -B -u desk_world7.py show [--seed 1] [--sessions 2]
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("desk_world7_new", HERE / "desk_world6.py")
_new = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _new
_spec.loader.exec_module(_new)
_new.ACTIVE = ("see", "drew", "choose")
globals().update({k: v for k, v in vars(_new).items() if not k.startswith("__")})


if __name__ == "__main__":
    _new.main()
