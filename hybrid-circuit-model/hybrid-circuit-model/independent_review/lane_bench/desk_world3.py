"""v1.1's text with the picture said before it is drawn from memory (16 December 2026).
Written by Claude (an AI assistant made by Anthropic). Pass marks of its first runs: pass_marks_v1_pilot4.txt.

WHY. Pilot 2 (pass_marks_v1_pilot2.txt, NOTE 3) found two things about networks taught desk_world2.py's text.
Named in the request, a picture never practised is drawn right 46 times in 100. Drawn from memory, 3 times in 100.
Yet in words their memory already holds the picture in parts: after "Make it big." they say the whole picture as
often when it is a never-practised one as when it is a practised one. So the parts are there and the drawing
from memory does not use them.
This text asks for the smallest change that could let it: the reply to "Draw my picture." says the picture and
then draws it, on one line:
    Q: Draw my picture.
    A: Your picture is a big left square going right: 666666888888444444222222
Saying the picture is the thing memory can already do in parts. Drawing a picture whose words have just been said
is the thing the named request already does. Nothing else differs from desk_world2.py: this module is that module
with its switch SAY_FIRST on, the same generator read from the same file, so the two texts are the same to the
character everywhere but in those replies.
A pen or a screen takes the steps after the colon (steps_of).

usage (from lane_bench/):
  python -I -B -u desk_world3.py check
  python -I -B -u desk_world3.py show [--seed 1] [--sessions 2]
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("desk_world3_text", HERE / "desk_world2.py")
_text = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _text                             # its selftest looks itself up by this name
_spec.loader.exec_module(_text)
_text.SAY_FIRST = True
globals().update({k: v for k, v in vars(_text).items() if not k.startswith("__")})


if __name__ == "__main__":
    _text.main()
