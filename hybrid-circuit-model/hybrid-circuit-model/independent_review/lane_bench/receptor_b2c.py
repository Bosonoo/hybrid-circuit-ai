"""B2c: the rest of step 1 with more practice (12 December 2026).
Marks and predictions, written before this script ran: pass_marks_receptor_b2c.txt.

Runs receptor.py's arms (receptor.py unchanged) on step 1's other tasks, and reads each score as step1_digest.py reads
it: pooled symbols for the dials (e3), the labelled-lanes-off view for the general lane (e5), on the named target at
unseen positions (e7).

usage:
  python -I -B -u receptor_b2c.py <run> --arm 0|RB --updates 4000 [--seed 1] [--out folder] [--threads 2]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import receptor as R  # noqa: E402

R.RUNS = R.RUNS + ("e3.dials4x4", "e3.dials8x8", "e5.port_dropout", "e5.general_only", "e7")


def mark_value(run, final):
    """The score each mark is about, read as step1_digest.py reads it."""
    if run.startswith("e3."):
        return final["test"]["pooled_symbols_right_pct_unseen_words"]
    if run.startswith("e5."):
        return final["port_off"]["3"]["words_right_pct"]
    if run == "e7":
        return final["unseen_cells"]["on_named_target_pct"]
    if run == "e6":
        return final["unseen_cells"]["on_target_pct"]
    if run in ("e1", "e4"):
        return final["test"]["4"]["words_right_pct"]
    return final["test"]["3"]["words_right_pct"]


R.mark_value = mark_value

if __name__ == "__main__":
    R.main()
