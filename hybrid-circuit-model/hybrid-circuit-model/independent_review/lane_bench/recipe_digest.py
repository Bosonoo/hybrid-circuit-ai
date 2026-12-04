"""Digest of the calmer-recipe results in results/recipe/.

usage: python -I -B recipe_digest.py [--task e1] [--seed 1] [--detail <name>] [--trace <name> <from> <to>]
  no options        one line per run (final score, largest fall, the averaged twin), then the check-by-check curves
  --detail <name>   the check-by-check records of one run (gradient sizes, how far each group of settings moved)
  --trace ...       loss and gradient size update by update for one run, between two update numbers
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent / "results" / "recipe"
A = sys.argv[1:]


def opt(flag, n=1, default=None):
    if flag not in A:
        return default
    i = A.index(flag)
    return A[i + 1] if n == 1 else A[i + 1:i + 1 + n]


TASK, SEED = opt("--task"), opt("--seed")


def largest_fall(vals):
    """The biggest gap, at any check, between the best check so far and that check."""
    best, worst, at = -1.0, 0.0, None
    for i, v in enumerate(vals):
        best = max(best, v)
        if best - v > worst:
            worst, at = best - v, i
    return worst, at


def finals(d, which):
    """(score at the mark, the same at 8 steps per beat, a second figure)."""
    f = d[which]
    if d["task"] == "e6":
        return (f["unseen_cells"]["on_target_pct"], f["unseen_cells_at_8_steps_per_beat"]["on_target_pct"],
                f["seen_cells"]["on_target_pct"])
    t = f["test"]
    eight = t.get("at_8_steps_per_beat", {}).get("words_right_pct")
    return t[str(d["mark_len"])]["words_right_pct"], eight, t["pooled_symbols_right_pct_unseen_words"]


def load():
    out = []
    for p in sorted(R.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "task" not in d:                                      # not a recipe run (the autopsy file)
            continue
        if (TASK and d["task"] != TASK) or (SEED and str(d["seed"]) != SEED):
            continue
        out.append(d)
    return sorted(out, key=lambda d: (d["task"], d["seed"], d["name"]))


def f1(x):
    return "  n/a" if x is None else f"{x:5.1f}"


def summary():
    runs = load()
    print("task name            seed | final  at8   2nd | fall  at   first90 | avg: final  at8  fall | checks>=90 | secs")
    for d in runs:
        k = d["score_key"]
        raw = [c[k] for c in d["curve"]]
        avg = [c["avg_" + k] for c in d["curve"]]
        fr, er, sr = finals(d, "final")
        fa, ea, _ = finals(d, "final_avg")
        fall, at = largest_fall(raw)
        fall_a, _ = largest_fall(avg)
        first = next((c["update"] for c in d["curve"] if c[k] >= 90.0), None)
        n90 = sum(1 for v in raw if v >= 90.0)
        print(f"{d['task']:4s} {d['name']:15s} s{d['seed']} | {f1(fr)} {f1(er)} {f1(sr)} | {fall:4.0f} "
              f"{d['curve'][at]['update'] if at is not None else 0:5d} {str(first):>7s} | {f1(fa)} {f1(ea)} {fall_a:4.0f} "
              f"| {n90:3d} | {d['seconds']:.0f}")
    print()
    for d in runs:
        k = d["score_key"]
        print(f"{d['task']} {d['name']} s{d['seed']}")
        print("   raw: " + " ".join(f"{c[k]:.0f}" for c in d["curve"]))
        print("   avg: " + " ".join(f"{c['avg_' + k]:.0f}" for c in d["curve"]))
        print("  loss: " + " ".join(f"{c['loss']:.2f}" for c in d["curve"]))


def detail(name):
    for d in load():
        if d["name"] != name:
            continue
        k = d["score_key"]
        print(f"{d['task']} {d['name']} s{d['seed']}  recipe {d['recipe']}")
        print("update score  avg   loss  lossmax gradmed gradmax clip%  rate  moved(links, gates, rest)  outscale ingain")
        for c in d["curve"]:
            print(f"{c['update']:6d} {c[k]:5.1f} {c['avg_' + k]:5.1f} {c['loss']:6.3f} {c['loss_max']:6.3f} {c['grad_median']:7.4f} "
                  f"{c['grad_max']:7.4f} {c['clipped_pct']:5.1f} {c['rate']:5.2f}  {c['moved']}  {c['out_scale']} {c['in_gain']}")


def trace(name, lo, hi):
    for d in load():
        if d["name"] != name:
            continue
        ls, gs = d["trace"]["loss"], d["trace"]["grad_norm"]
        print(f"{d['task']} {d['name']} s{d['seed']} updates {lo}..{hi}: update loss gradient")
        row = []
        for u in range(lo, min(hi, len(ls))):
            row.append(f"{u + 1}:{ls[u]:.2f}/{gs[u]:.3f}")
            if len(row) == 8:
                print("  " + "  ".join(row))
                row = []
        if row:
            print("  " + "  ".join(row))


if "--detail" in A:
    detail(opt("--detail"))
elif "--trace" in A:
    n, lo, hi = opt("--trace", 3)
    trace(n, int(lo), int(hi))
else:
    summary()
