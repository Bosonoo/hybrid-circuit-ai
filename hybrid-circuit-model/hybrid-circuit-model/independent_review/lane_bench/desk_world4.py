"""v1.1's text with legs said before they are drawn, and with paths (16 December 2026).
Written by Claude (an AI assistant made by Anthropic). Pass marks of its first runs: pass_marks_v1_pilot5.txt.

WHY. Pilot 2's networks draw a never-practised picture right 46 times in 100 when it is named, and a look at what
they draw instead (pass_marks_v1_pilot2.txt, NOTE 4) shows where it goes wrong: the size and the direction are
kept and the shape's later legs are not. They stop a leg short or turn the wrong way. A shape's legs do not depend
on its size, but drawn as steps they are tangled with it: the third leg begins after 6 steps of a small picture
and after 12 of a big one, at a place in the reply this size and shape never reached together in practice.
This text takes the legs apart from the steps, in two ways, on top of desk_world3.py's change:
  1. LEGS FIRST. Every drawing says its legs before it draws them, a letter a leg (r right, u up, l left, d down):
         Q: Draw a big left square going right.
         A: ruld: 666666888888444444222222
     The letters are the same at every size, so a held-back picture's are practised at three other sizes; the
     steps then follow legs that have just been said. From memory the picture is said first, as in desk_world3.py:
         Q: Draw my picture.
         A: Your picture is a big left square going right: ruld: 666666888888444444222222
  2. PATHS. Half the drawings asked for outright are of a path, named by its legs and not by a shape:
         Q: Draw a small path going up, right, up, left, up.
         A: ururu... (the letters), a colon, and the steps
     There are 124 runs of one to five legs, each a quarter turn from the one before; 32 of them are the eight
     shapes going their four ways. No shape word helps with a path, so its steps can only come from its legs:
     that is the practice that should make the steps follow the legs for the shapes too.
Held back from practice: the sixteen held-back pictures, in every kind of turn and as paths; 15 runs of legs at
every size; one size of 39 other runs. Test readers meet them all.
A pen or a screen still takes what follows the last colon, and every 6, 8, 4 or 2 in the text is a pen step.
This module is desk_world2.py with its switches SAY_FIRST, SAY_LEGS and PATHS on: the same generator read from the
same file. desk_world5.py is the same without the paths.

usage (from lane_bench/):
  python -I -B -u desk_world4.py check
  python -I -B -u desk_world4.py show [--seed 1] [--sessions 2]
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("desk_world4_text", HERE / "desk_world2.py")
_text = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _text                             # its selftest looks itself up by this name
_spec.loader.exec_module(_text)
_text.SAY_FIRST = _text.SAY_LEGS = _text.PATHS = True
globals().update({k: v for k, v in vars(_text).items() if not k.startswith("__")})


if __name__ == "__main__":
    _text.main()
