"""Recreate CF2's D4 owner draws and separate day inputs from score sheets."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import rm, d3
import cg_native_sleep as prev
from lessons import WORK, Q, words, save_json


def main():
    rm.set_data("turns12")
    f = d3.Facts(rm.vocab_of_text())
    keys = {}
    user = {}
    for s in (1, 2, 3):
        for owner in range(4):
            name = f"{s}_{owner}"
            one, a = prev.day_one(f, s, owner)
            two, _, kept, b = prev.day_two(f, s, owner, one)
            user[name] = [[q for run in runs for q, _ in run] for runs in (a, b)]
            assert all(0 < len(words(q)) <= Q for day in user[name] for q in day)
            assert len(kept) == len(two["changed"]) == 4
            assert all(two["final"][i] != one["final"][i] for i in two["changed"])
            assert len(one["corrected"]) == 3
            keys[name] = dict(first=one["first"], correct=one["corrected"], one=one["final"],
                              two=two["final"], changed=two["changed"], kept=kept, made=one["made"])
    save_json(WORK / "day_inputs.json", user)
    save_json(WORK / "day_labels.json", keys)
    print(len(keys), "owners. Two days per owner, user turns and scoring keys separated.")


if __name__ == "__main__":
    main()
