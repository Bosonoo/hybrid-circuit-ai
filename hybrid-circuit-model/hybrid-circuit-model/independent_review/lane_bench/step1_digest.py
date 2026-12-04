"""Score the step-1 runs against the eleven marks of pass_marks_step1.txt and print the tables.

usage: python -I -B step1_digest.py [main] [second] [flat]      (no argument = all three)
  main    the fixed start at 1,500 updates (results/step1/rest), beside the first set and the standard network
  second  the second pass at 4,000 updates (results/step1/rest_4000; E1 from results/recipe/e1_rest0_s*.json)
  flat    the flat start against the picked start, run by run
Runs that have not finished show as "-".
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"
S1 = R / "step1"
SEEDS = (1, 2, 3)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="backslashreplace")


# ------------------------------------------------------------------------------------------ loading
def load(folder, exp):
    """{seed: {run name: run}} from every lane_bench-style file of one experiment in a folder."""
    out = {}
    for p in sorted(Path(folder).glob(f"{exp}_s*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "runs" in d:
            out.setdefault(d["seed"], {}).update(d["runs"])
    return out


def load_recipe_e1():
    """The 4,000-update copy-typing runs of the recipe study, in the same shape."""
    out = {}
    for seed in SEEDS:
        p = R / "recipe" / f"e1_rest0_s{seed}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            out[seed] = {"circuit": dict(curve=d["curve"], final=d["final"], seconds=d["seconds"], updates=d["updates"])}
    return out


_cache = {}


def runs(folder, exp):
    key = (str(folder), exp)
    if key not in _cache:
        _cache[key] = load(folder, exp)
    return _cache[key]


def names(run):
    exp, _, sub = run.partition(".")
    return exp, (f"{sub}/circuit" if sub else "circuit"), (f"{sub}/gru" if sub else "gru")


# ------------------------------------------------------------------------------------------ the scores
def words(view, length):
    return lambda f: f[view][str(length)]["words_right_pct"]


def pooled(view="test"):
    return lambda f: f[view]["pooled_symbols_right_pct_unseen_words"]


def cells(key):
    return lambda f: f["unseen_cells"][key]


def eight_words(view, length):
    return lambda f: (f[view][str(length)]["words_right_pct"], f[view]["at_8_steps_per_beat"]["words_right_pct"])


def eight_cells(key):
    return lambda f: (f["unseen_cells"][key], f["unseen_cells_at_8_steps_per_beat"][key])


# (mark number or None, run, label, score, mark, the same score at 4 and 8 steps or None, the score's name in the checks)
ROWS = [
    (1, "e1", "E1 copy-typing: unseen 4-symbol words", words("test", 4), 90.0, eight_words("test", 4), "words_right_pct"),
    (2, "e2.labelled", "E2 one lane per symbol: unseen 3-symbol words", words("test", 3), 90.0, None, "words_right_pct"),
    (3, "e2.binary", "E2 four shared on/off lanes: unseen 3-symbol words", words("test", 3), 90.0, None, "words_right_pct"),
    (4, "e2.level", "E2 one lane, by level: unseen 3-symbol words", words("test", 3), 90.0, None, "words_right_pct"),
    (5, "e2.pulse", "E2 one lane, by pulse length: unseen 3-symbol words", words("test", 3), 90.0, None, "words_right_pct"),
    (6, "e3.dials4x4", "E3a two dials, 16 keys: symbols right (pooled)", pooled(), 95.0, eight_words("test", 4), "symbols_right_pct"),
    (7, "e3.dials8x8", "E3b two dials, 64 keys: symbols right (pooled)", pooled(), 90.0, eight_words("test", 2), "symbols_right_pct"),
    (8, "e4", "E4 typing at its own pace: unseen 4-symbol words", words("test", 4), 90.0, eight_words("test", 4), "words_right_pct"),
    (9, "e5.port_dropout", "E5b general lane, labelled lanes off in the test: unseen 3-symbol words", words("port_off", 3), 90.0, None,
     "port_off_words_right_pct"),
    (10, "e6", "E6 pointer: on target at unseen positions", cells("on_target_pct"), 90.0, eight_cells("on_target_pct"), "on_target_pct"),
    (11, "e7", "E7 named target: on the named one at unseen positions", cells("on_named_target_pct"), 85.0,
     eight_cells("on_named_target_pct"), "on_named_target_pct"),
    # no mark
    (None, "e3.labelled16", "E3 one output per key, 16 keys: symbols right (pooled)", pooled(), None, eight_words("test", 4), "words_right_pct"),
    (None, "e3.labelled64", "E3 one output per key, 64 keys: symbols right (pooled)", pooled(), None, eight_words("test", 2), "words_right_pct"),
    (None, "e5.both_always", "E5a both always on, labelled lanes off in the test", words("port_off", 3), None, None, "port_off_words_right_pct"),
    (None, "e5.both_always", "E5a both always on, everything on in the test", words("both_on", 3), None, None, "both_on_words_right_pct"),
    (None, "e5.both_always", "E5a both always on, general lane off in the test", words("general_off", 3), None, None, "general_off_words_right_pct"),
    (None, "e5.port_dropout", "E5b switching-off, everything on in the test", words("both_on", 3), None, None, "both_on_words_right_pct"),
    (None, "e5.port_dropout", "E5b switching-off, general lane off in the test", words("general_off", 3), None, None, "general_off_words_right_pct"),
    (None, "e5.general_only", "E5c general lane only", words("port_off", 3), None, None, "port_off_words_right_pct"),
]

# the one score per run used for the flat-start comparison (the score the first report showed for that run)
HEADLINE = {"e1": 0, "e2.labelled": 1, "e2.binary": 2, "e2.level": 3, "e2.pulse": 4, "e3.dials4x4": 5, "e3.dials8x8": 6, "e4": 7,
            "e5.port_dropout": 8, "e6": 9, "e7": 10, "e3.labelled16": 11, "e3.labelled64": 12, "e5.both_always": 14,
            "e5.general_only": 18}


def get(table, seed, name, fn):
    try:
        return fn(table[seed][name]["final"])
    except (KeyError, TypeError):
        return None


def curve_of(table, seed, name):
    try:
        return table[seed][name]["curve"]
    except KeyError:
        return None


def largest_fall(curve, key, above=None):
    best, fall = -1e9, 0.0
    for c in curve:
        v = c[key]
        if above is None or best > above:
            fall = max(fall, best - v)
        best = max(best, v)
    return fall


def first_reach(curve, key, level):
    for c in curve:
        if c[key] >= level:
            return c["update"]
    return None


def fmt(x, w=6, d=1):
    return f"{'-':>{w}}" if x is None else f"{x:>{w}.{d}f}"


# ------------------------------------------------------------------------------------------ the tables
def marks_table(title, folder, e1_from_recipe=False):
    print(f"\n{'=' * 110}\n{title}\n{'=' * 110}")
    verdicts, summary = {}, {}
    for no, run, label, score, mark, eight, ckey in ROWS:
        exp, cname, gname = names(run)
        new = load_recipe_e1() if (e1_from_recipe and run == "e1") else runs(folder, exp)
        old = runs(R, exp)
        gru = dict(runs(R, exp))
        for seed, v in runs(S1 / "gru", exp).items():
            gru.setdefault(seed, {}).update(v)
        if not any(seed in new and cname in new[seed] for seed in SEEDS):
            continue
        head = f"MARK {no:2d}" if no else "no mark"
        print(f"\n{head}  {label}" + (f"   (mark: at least {mark:.0f}%)" if mark else ""))
        print(f"   seed   fixed start  {'':7s} first set   at 8 steps   largest fall   first check at mark   standard network")
        hits, vals = 0, []
        for seed in SEEDS:
            v = get(new, seed, cname, score)
            vals.append(v)
            verdict = "" if (mark is None or v is None) else ("PASS" if v >= mark else "miss")
            hits += verdict == "PASS"
            e = get(new, seed, cname, eight) if eight else None
            e_txt = f"{e[0]:.0f}>{e[1]:.0f}" if e else "-"
            cv = curve_of(new, seed, cname)
            fall = largest_fall(cv, ckey) if cv else None
            reach = first_reach(cv, ckey, mark) if (cv and mark) else None
            print(f"   {seed}      {fmt(v)}  {verdict:7s}      {fmt(get(old, seed, cname, score))}      {e_txt:>8s}        {fmt(fall, 5, 0)}"
                  f"            {str(reach) if reach else '-':>6s}              {fmt(get(gru, seed, gname, score))}")
        summary[label] = vals
        if mark is not None:
            done = sum(v is not None for v in vals)
            verdicts[no] = ("PASSED" if hits == 3 else "PARTLY" if hits else "FAILED") if done == 3 else f"{done} of 3 seeds finished"
            print(f"   => {verdicts[no]}" + (f" ({hits} of 3 seeds)" if done == 3 else ""))
    if verdicts:
        print("\nSUMMARY: " + "; ".join(f"{no}: {v}" for no, v in sorted(verdicts.items())))
        print(f"Marks PASSED on all three seeds: {sum(v == 'PASSED' for v in verdicts.values())} of {len(verdicts)} judged")
    return verdicts, summary


def steadiness(folder):
    print("\nSTEADINESS (largest fall from a check that was above 50%; my prediction: none over 25)")
    worst = []
    for run, i in HEADLINE.items():
        _, _, _, _, _, _, ckey = ROWS[i]
        exp, cname, _ = names(run)
        t = runs(folder, exp)
        for seed in SEEDS:
            cv = curve_of(t, seed, cname)
            if cv:
                worst.append((largest_fall(cv, ckey, above=50.0), run, seed))
    for fall, run, seed in sorted(worst, reverse=True)[:8]:
        print(f"   {run:16s} s{seed}: {fall:.0f}")
    print(f"   runs counted: {len(worst)}; over 25: {sum(f > 25 for f, _, _ in worst)}")


def flat_table():
    print(f"\n{'=' * 110}\nFLAT START against the picked start, 1,500 updates (no mark; 'as good' = no more than 5 points below on 2 of 3 seeds)\n{'=' * 110}")
    good = judged = 0
    for run, i in HEADLINE.items():
        _, _, label, score, _, _, _ = ROWS[i]
        exp, cname, _ = names(run)
        a, b = runs(S1 / "rest", exp), runs(S1 / "flat", exp)
        pairs = [(get(a, s, cname, score), get(b, s, cname, score)) for s in SEEDS]
        have = [(x, y) for x, y in pairs if x is not None and y is not None]
        verdict = "-"
        if len(have) == 3:
            judged += 1
            ok = sum(y >= x - 5.0 for x, y in have) >= 2
            good += ok
            verdict = "as good" if ok else "WORSE"
        print(f"   {run:16s} picked {' / '.join(fmt(x, 5) for x, _ in pairs)}   flat {' / '.join(fmt(y, 5) for _, y in pairs)}   {verdict}")
    print(f"   as good on {good} of {judged} runs judged (my prediction: at least 12 of 15)")


def main():
    want = sys.argv[1:] or ["main", "second", "flat"]
    if "main" in want:
        marks_table("STEP 1, MAIN RUNS: one fixed start, 1,500 updates (the original practice)", S1 / "rest")
        steadiness(S1 / "rest")
    if "second" in want:
        marks_table("STEP 1, SECOND PASS: the same with 4,000 updates, for the runs that missed a mark (and their partners)",
                    S1 / "rest_4000", e1_from_recipe=True)
    if "flat" in want:
        flat_table()


if __name__ == "__main__":
    main()
