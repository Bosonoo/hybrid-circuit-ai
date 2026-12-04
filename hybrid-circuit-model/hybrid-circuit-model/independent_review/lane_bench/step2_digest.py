"""Score the step-2 runs against pass_marks_step2.txt and print the tables.

usage: python -I -B step2_digest.py [results folder]      (default results/step2)
Runs that have not finished show as "-".
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "step2"
SEEDS = (1, 2, 3)
VERSIONS = ("A", "B", "C", "C32", "gru")
LABEL = dict(A="A  small capacitors (the bench as it was)", B="B  64 large capacitors", C="C  64 isolated large capacitors, 64-bit",
             C32="C32  the same in 32-bit", gru="standard network")
HOLD = (0, 10, 25, 50, 100, 250, 500, 1000, 3000)
MARK = 90.0
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="backslashreplace")


def load(version, seed):
    p = R / f"{version}_s{seed}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt(x, w=5, d=1):
    return f"{'-':>{w}}" if x is None else f"{x:>{w}.{d}f}"


def largest_fall(curve, key="words_right_pct"):
    best, fall = -1e9, 0.0
    for c in curve:
        fall = max(fall, best - c[key])
        best = max(best, c[key])
    return fall


def first_reach(curve, level=MARK, key="words_right_pct"):
    for c in curve:
        if c[key] >= level:
            return c["update"]
    return None


def at(d, gap):
    return None if d is None else d["final"]["hold"][str(gap)]["words_right_pct"]


data = {v: {s: load(v, s) for s in SEEDS} for v in VERSIONS}
have = [v for v in VERSIONS if any(data[v][s] for s in SEEDS)]

print("=" * 118)
print("STEP 2: never-practised 3-symbol words typed back after a silence. MARK: at least 90% after 2 s, on all three seeds")
print("=" * 118)
verdict = {}
for v in have:
    scores = [at(data[v][s], 100) for s in SEEDS]
    done = sum(x is not None for x in scores)
    hits = sum(x is not None and x >= MARK for x in scores)
    verdict[v] = ("PASSES" if hits == 3 else "PARTLY" if hits else "FAILS") if done == 3 else f"{done} of 3 finished"
    print(f"\n{LABEL[v]}   => {verdict[v]}" + (f" ({hits} of 3 seeds)" if done == 3 else ""))
    print("   seed | silence:   0    0.2s   0.5s    1s     2s     5s  |  10s    20s    60s  | 2s at 8 steps | no silence, during practice: first 90% | 2s: first 90%, largest fall | minutes")
    for s in SEEDS:
        d = data[v][s]
        if d is None:
            print(f"   {s}    | -")
            continue
        h = [at(d, g) for g in HOLD]
        e8 = d["final"].get("at_8_steps_2s", {}).get("words_right_pct")
        cv = d["curve"]
        print(f"   {s}    |         {fmt(h[0])}  {fmt(h[1])}  {fmt(h[2])}  {fmt(h[3])}  {fmt(h[4])}  {fmt(h[5])}  | {fmt(h[6])}  {fmt(h[7])}  {fmt(h[8])}  |"
              f"     {fmt(e8)}     |            {str(first_reach(cv, key='gap0_words_right_pct')):>6s}                  |"
              f"   {str(first_reach(cv)):>6s}   {largest_fall(cv):5.0f}       | {d['seconds'] / 60:5.0f}")

print("\n" + "=" * 118)
print("WHERE THE WORD IS HELD (circuits; 2 s test): the score, then with the 64 points reset at the end of the silence, then with the other 192 reset")
print("=" * 118)
for v in have:
    if v == "gru":
        continue
    for s in SEEDS:
        d = data[v][s]
        if d is None:
            continue
        f = d["final"]
        print(f"   {v:3s} s{s}: plain {fmt(at(d, 100))}   reset the 64: {fmt(f['reset_the_64_at_2s']['words_right_pct'])}   "
              f"reset the 192: {fmt(f['reset_the_192_at_2s']['words_right_pct'])}   | no silence: plain {fmt(at(d, 0))}, "
              f"reset the 64 {fmt(f['reset_the_64_no_silence']['words_right_pct'])}, reset the 192 {fmt(f['reset_the_192_no_silence']['words_right_pct'])}")

print("\n" + "=" * 118)
print("TIME CONSTANTS half-way through a 2 s silence (capacitor / total conductance), median [10th to 90th percentile], seconds")
print("=" * 118)
for v in have:
    if v == "gru":
        continue
    for s in SEEDS:
        d = data[v][s]
        if d is None:
            continue
        row = []
        for when in ("time_constants_before", "time_constants_after"):
            for grp in ("the_64", "the_192"):
                t, g, c = d[when][grp]["time_constant_s"], d[when][grp]["total_conductance"], d[when][grp]["capacitor_s"]
                row.append(f"{grp} tau {t['median']:.3g} [{t['p10']:.3g} to {t['p90']:.3g}] g {g['median']:.3g} C {c['median']:.3g}")
        print(f"   {v:3s} s{s}: before: {row[0]} | {row[1]}")
        print(f"   {'':6s}  after:  {row[2]} | {row[3]}")

print("\n" + "=" * 118)
print("WHAT IT DECIDES (the rule fixed in pass_marks_step2.txt)")
print("=" * 118)
full = all(verdict.get(v) in ("PASSES", "PARTLY", "FAILS") for v in ("A", "B", "C", "gru"))
if not full:
    print("   not all of A, B, C and the standard network have finished on three seeds")
else:
    print(f"   standard network: {verdict['gru']}" + ("" if verdict["gru"] == "PASSES" else "  -> the test is NOT valid as designed"))
    if verdict["A"] == "PASSES":
        print("   1. A passes: at this size a 2-second pause needs neither large capacitors nor a memory part")
    elif verdict["B"] == "PASSES":
        print("   2. A does not pass, B passes: large capacitors are enough; no isolated memory part is needed")
    elif verdict["C"] == "PASSES":
        print("   3. B does not pass, C passes: the isolated memory part earns its place")
    else:
        print("   4. no circuit version passes: second round")
    # the C32 rule
    b2, c2 = [at(data["B"][s], 100) for s in SEEDS], [at(data["C"][s], 100) for s in SEEDS]
    b5, c5 = [at(data["B"][s], 250) for s in SEEDS], [at(data["C"][s], 250) for s in SEEDS]
    more_seeds = sum(x >= MARK for x in c2) > sum(x >= MARK for x in b2)
    ten_2 = sum(c - b >= 10 for b, c in zip(b2, c2)) >= 2
    ten_5 = sum(c - b >= 10 for b, c in zip(b5, c5)) >= 2
    print(f"   C32 rule: C passes on more seeds than B: {more_seeds}; C at least 10 above B on two seeds at 2 s: {ten_2}; at 5 s: {ten_5}"
          f"  -> C32 {'IS' if (more_seeds or ten_2 or ten_5) else 'is not'} run")
