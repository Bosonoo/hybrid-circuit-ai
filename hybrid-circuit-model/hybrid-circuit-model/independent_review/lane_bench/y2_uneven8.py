#!/usr/bin/env python3
"""Y2, second recipe: uneven typing on an eighth of practice turns (Y2's recipe otherwise unchanged).

Written 12 December 2026 by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_y2_uneven8.txt.

  python -I -B -u y2_uneven8.py train --seed 1
  python -I -B -u y2_uneven8.py digest

Runs y2_uneven.py with P_UNEVEN = 0.125. Networks: timing_<stage>_HdtU8_s<seed>.pt; results: results/y2_uneven/HdtU8_s<seed>.json.
The original H-dt's re-test (results/y2_uneven/Hdt_s<seed>.json, 12 Dec, same kind of card) is the comparison.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import remember as rm  # noqa: E402
import y2_uneven as y2  # noqa: E402

y2.P_UNEVEN = 0.125
y2.ckpt = lambda stage, seed: rm.WORK / f"timing_{stage}_HdtU8_s{seed}.pt"
_evaluate = y2.evaluate


def evaluate(net, vocab, seed, dev, name, extra=None):
    return _evaluate(net, vocab, seed, dev, "HdtU8" if name == "HdtU" else name, extra)


y2.evaluate = evaluate


def digest():
    out = y2.OUT
    lines = ["Y2, SECOND RECIPE: UNEVEN TYPING ON AN EIGHTH OF TURNS (y2_uneven8.py; pass_marks_y2_uneven8.txt). New-pairing naming, %.",
             "net    seed | even (0 s)  60 s  | uneven typing | new subjects 0 s | follow-up 0 s | Y2a  Y2b"]
    verdict = []
    for seed in (1, 2, 3):
        for name in ("Hdt", "HdtU", "HdtU8"):
            p = out / f"{name}_s{seed}.json"
            if not p.exists():
                lines.append(f"{name:6s} {seed}    | not finished")
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            pz = r["pauses"]
            e0, e60 = pz["0s"]["new_pairing_named_pct"], pz["60s"]["new_pairing_named_pct"]
            slow = r["slow_typing"]["new_pairing_named_pct"]
            mark = ""
            if name == "HdtU8" and (out / f"Hdt_s{seed}.json").exists():
                o = json.loads((out / f"Hdt_s{seed}.json").read_text(encoding="utf-8"))["pauses"]
                a = slow >= e0 - 5.0
                b = e0 >= o["0s"]["new_pairing_named_pct"] - 2.0 and e60 >= o["60s"]["new_pairing_named_pct"] - 2.0
                verdict.append(a and b)
                mark = f"{'ok' if a else 'x':4s} {'ok' if b else 'x'}"
            lines.append(f"{name:6s} {seed}    | {e0:6.1f}     {e60:6.1f} | {slow:6.1f}        | {pz['0s']['new_subject_named_pct']:6.1f}           | "
                         f"{pz['0s']['followup_named_pct']:6.1f}        | {mark}")
    lines.append("")
    lines.append(f"Y2 (an eighth of turns): {'PASS' if len(verdict) == 3 and all(verdict) else ('FAIL' if len(verdict) == 3 else 'not judged yet')}"
                 " (prediction 55%)")
    text = "\n".join(lines) + "\n"
    (out / "digest_eighth.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "digest":
        digest()
        print("exit=0", flush=True)
    else:
        y2.main()
