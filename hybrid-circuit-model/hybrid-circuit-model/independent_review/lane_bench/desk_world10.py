"""A real thing and a drawing of it, at half the share (16 December 2026): desk_world9.py's text with one turn in
twenty of its two new kinds where that text has one in ten. Written by Claude (an AI assistant made by Anthropic).
Pass marks of its first runs: pass_marks_v1_pilot9.txt.

WHY. desk_world9.py's first runs (pass_marks_v1_pilot8.txt, NOTE 2) learnt its two kinds of turn at pilot size: a
drawing shown is named, a real thing shown is called real and named, and the companion's own drawing of a real
thing is clean. The same runs lost some of their talk and of their memory of pictures never practised, more than
that pilot's marks allowed. Its rule, written before the run, gives the next step: the same turns, half as many.
  see    steps are shown and it says what they are. A real thing it calls real, and names the same thing:
             Q: What is this: 666888?        A: ru: a small left corner going right.
             Q: What is this: 68626888?      A: ru: a real small left corner going right.
  own    it is shown a thing, most often a real one, and asked for its own drawing of it:
             Q: Draw this: 68626888.         A: ru: 666888
Nothing else differs from desk_world9.py: the same generator (desk_world6.py, read from the same file with the same
switches), the same two kinds in the same proportion to each other, the same real things, the same held-back things
shown only to test readers. About one turn in twenty is of these kinds (P_NEW 0.05). Every other turn is
desk_world4.py's.

usage (from lane_bench/):
  python -I -B -u desk_world10.py check
  python -I -B -u desk_world10.py show [--seed 1] [--sessions 2]
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("desk_world10_new", HERE / "desk_world6.py")
_new = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _new
_spec.loader.exec_module(_new)
_new.FOCUS, _new.P_NEW = dict(see=2, own=1), 0.05            # desk_world9.py's two kinds, half as often
_new.P_REAL = 0.65                                           # as desk_world9.py: about as many real things shown as clean ones
globals().update({k: v for k, v in vars(_new).items() if not k.startswith("__")})


if __name__ == "__main__":
    _new.main()
