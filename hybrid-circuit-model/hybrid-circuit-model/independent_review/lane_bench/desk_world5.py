"""v1.1's text with legs said before they are drawn, without paths (16 December 2026).
Written by Claude (an AI assistant made by Anthropic). Pass marks of its first runs: pass_marks_v1_pilot5.txt.

desk_world4.py says why legs are said first, and adds paths. This text is the half without the paths: every
drawing says its legs before it draws them ("ruld: 666666888888444444222222"), a drawing from memory says the
picture before that, and nothing else differs from desk_world3.py's text. It is here to tell the two halves apart:
whether saying the legs is enough, or whether it takes paths, whose steps can only come from their legs.
This module is desk_world2.py with its switches SAY_FIRST and SAY_LEGS on: the same generator read from the same
file.

usage (from lane_bench/):
  python -I -B -u desk_world5.py check
  python -I -B -u desk_world5.py show [--seed 1] [--sessions 2]
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("desk_world5_text", HERE / "desk_world2.py")
_text = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _text                             # its selftest looks itself up by this name
_spec.loader.exec_module(_text)
_text.SAY_FIRST = _text.SAY_LEGS = True
globals().update({k: v for k, v in vars(_text).items() if not k.startswith("__")})


if __name__ == "__main__":
    _text.main()
