"""A real thing and a drawing of it (16 December 2026): desk_world4.py's text with things shown, clean and real, and
the companion's own drawing of a thing it is shown. Written by Claude (an AI assistant made by Anthropic). Pass marks
of its first runs: pass_marks_v1_pilot8.txt.

WHY. The owner sent a picture on 15 December: a photograph of a fox, and beside it a drawing of the same fox in the
same pose. His question: can the model come to understand the difference between the real thing and a drawn version
of it, and then try its own. A photograph is far out of this model's reach. The same idea fits its world of pen
steps:
  a drawing   is clean: every leg the same length, nothing else.            666888
  a real thing is the same legs, rough: some legs have a bump in them,      68626888
               a step to one side, a step on, a step back. The bump goes
               round one of the leg's own steps, so a leg keeps its length,
               and it starts and ends with a step of its own. Nothing tiny
               is real: a leg of two steps has no room for a bump.
Two kinds of turn (desk_world6.py's generator, read from the same file with three switches set):
  see    steps are shown and it says what they are. Shown a real thing it says so, and names the same thing:
             Q: What is this: 666888?        A: ru: a small left corner going right.
             Q: What is this: 68626888?      A: ru: a real small left corner going right.
         To do it, it has to see the same legs through the bumps, and to see the bumps.
  own    it is shown a thing, most often a real one, and asked for its own drawing of it. It says the legs, then
         draws them clean: the real thing as a drawing.
             Q: Draw this: 68626888.         A: ru: 666888
A held-back picture's or path's steps, clean or real, are shown only to test readers. So a test reader is asked to
draw, from the real thing alone, a picture it has never drawn.
About one turn in ten is of these kinds (P_NEW 0.10): a third clean things shown, a third real things shown, a
third its own drawings. Every other turn is desk_world4.py's.

usage (from lane_bench/):
  python -I -B -u desk_world9.py check
  python -I -B -u desk_world9.py show [--seed 1] [--sessions 2]
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("desk_world9_new", HERE / "desk_world6.py")
_new = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _new
_spec.loader.exec_module(_new)
_new.FOCUS, _new.P_NEW = dict(see=2, own=1), 0.10
_new.P_REAL = 0.65                                           # about as many real things shown as clean ones: nothing tiny is real
globals().update({k: v for k, v in vars(_new).items() if not k.startswith("__")})


if __name__ == "__main__":
    _new.main()
