"""The confirmation tables of the recipe study: the champion's recipe beside the fixed start, seed by seed.

usage: python -I -B confirm_digest.py
Prints, for each test and seed: the final score (and the same at 8 steps per beat), the largest fall, the first
check at 90% or more, the score at update 1,500, and both marks.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results" / "recipe"
MARK = 90.0


def fall(vals):
    best, worst = -1.0, 0.0
    for v in vals:
        best = max(best, v)
        worst = max(worst, best - v)
    return worst


def finals(d, which="final"):
    f = d[which]
    if d["task"] == "e6":
        return f["unseen_cells"]["on_target_pct"], f["unseen_cells_at_8_steps_per_beat"]["on_target_pct"], f["seen_cells"]["on_target_pct"]
    t = f["test"]
    return t[str(d["mark_len"])]["words_right_pct"], t.get("at_8_steps_per_beat", {}).get("words_right_pct"), None


def main():
    print("test recipe seed | final  at8  seen | fall | first>=90 | at 1,500 | avg final / fall | mark1 mark2")
    for task in ("e1", "e2", "e6"):
        for name in ("base", "rest0", "flat0"):
            for seed in (1, 2, 3):
                p = R / f"{task}_{name}_s{seed}.json"
                if not p.exists():
                    continue
                d = json.loads(p.read_text(encoding="utf-8"))
                k = d["score_key"]
                raw = [c[k] for c in d["curve"]]
                avg = [c["avg_" + k] for c in d["curve"]]
                fin, at8, seen = finals(d)
                fin_a, _, _ = finals(d, "final_avg")
                first = next((c["update"] for c in d["curve"] if c[k] >= MARK), None)
                at1500 = next((c[k] for c in d["curve"] if c["update"] == 1500), None)
                seen_s = "     " if seen is None else f"{seen:5.1f}"
                at8_s = "  n/a" if at8 is None else f"{at8:5.1f}"
                print(f"{task}   {name:6s} s{seed}  | {fin:5.1f} {at8_s} {seen_s} | {fall(raw):4.0f} | {str(first):>9s} | "
                      f"{at1500:8.1f} | {fin_a:5.1f} / {fall(avg):3.0f}       | "
                      f"{'PASS' if fin >= MARK else 'fail'}  {'PASS' if fall(raw) <= 15.0 else 'fail'}")
            print()


if __name__ == "__main__":
    main()
