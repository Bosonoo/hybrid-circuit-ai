"""Make private L1 practice and panels from the existing local assets. No downloads."""
import json
import os
import re
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2] / "hybrid-circuit-model" / "hybrid-circuit-model" / "independent_review" / "lane_bench"
sys.path[:0] = [str(HERE), str(BASE)]
import cg_stream_check as cf3
import d3_facts as d3
import d4_sleep as d4
import answer_analysis as aa
import turns
from lessons import WORK, words, forms, save_json

rm = d3.rm


def short(f, tests, seed):
    """The original FT1-4 and FT6 case draws in order, no gold answers in prompts."""
    rng = np.random.default_rng(55_000 + seed)
    fill = [q["q"] for q in tests if q["set"] == "new pairing"]
    n = d3.N_CASES
    out = {}

    def cases(pool):
        def draw():
            s = int(rng.integers(8))
            return s, f.value(rng, s, pool)
        return [draw() for _ in range(n)]

    def gap(k):
        return [[fill[int(rng.integers(len(fill)))] for _ in range(n)] for _ in range(k)]

    def record(key, pairs, mid, old=None):
        out[key] = dict(turns=mid + [[f.ask(s) for s, _ in pairs]], pairs=pairs, old=old)

    def tell(values):
        return [f.tell(s, v) for s, v in values]

    for pool in ("held", "made"):
        for d in ((0, 1, 2, 6, 12) if pool == "held" else (0, 1, 2)):
            a = cases(pool)
            record(f"{pool}{d}", a, [tell(a)] + gap(d))
    a = cases("held")
    b = [(s, f.value(rng, s, "held", avoid=v)) for s, v in a]
    record("newest", b, [tell(a)] + gap(1) + [[f.correct(s, v) for s, v in b]], [v for _, v in a])
    a, b, c = [], [], []
    for _ in range(n):
        s, t = map(int, rng.choice(8, size=2, replace=False))
        v, w = f.value(rng, s, "held"), f.value(rng, t, "held")
        a.append((s, v))
        b.append((t, w))
        c.append(f.correct(s, f.value(rng, s, "held", avoid=v)))
    record("kept", b, [tell(a), tell(b), c])
    a, b = [], []
    for _ in range(n):
        s, t = map(int, rng.choice(8, size=2, replace=False))
        a.append((s, f.value(rng, s, "held")))
        b.append((t, None))
    record("unknown", b, [tell(a)] + gap(1), [v for _, v in a])
    a = cases("held")
    record("resume", a, [tell(a)])
    return out


def main():
    rm.set_data("turns12")
    f = d3.Facts(rm.vocab_of_text())
    train, held = d3.split_text(d3.load_text(rm.TEXT))
    tests = json.loads(rm.TESTSET.read_text(encoding="utf-8"))
    forbidden = {q["q"] for q in tests}
    assert not {q for q, _, _ in f.turns.recs} & forbidden
    made = {v.lower() for v in f.made}
    held_values = {v.lower() for pool in f.split.values() for v in pool["held"]}
    ordinary_words = set(re.findall(r"[a-z']+", train.lower()))
    assert not made & ordinary_words
    records = []
    for q, a, meta in f.turns.recs:
        if len(words(a)) > 15:
            continue
        if meta and meta["cat"] in turns.FOLLOW:
            fol = [meta["cat"] + "_" + meta["subject"], meta["pattern"], turns.follow_q(meta)]
        else:
            fol = None
        records.append([q, a, fol])
    extra = [qs + [q] for qs, q in d4.MORE_ASK]
    d = dict(ordinary=records, slots=d3.SLOTS, values=[
        [v for v in f.split[r["pool"]]["practice"] if v.lower() not in held_values | made]
        for r in d3.SLOTS], extra=extra, unknown=d3.UNKNOWN)
    # Draw new types from the same generator, excluding all original values and all corpus words.
    used = made | held_values | ordinary_words | {v.lower() for row in d["values"] for v in row}
    rng = np.random.default_rng(590513)
    novel = []
    while len(novel) < 16384:
        v = "".join(rng.choice(d3.SYL, size=rng.integers(2, 6))) + str(rng.choice(d3.ENDS))
        if v not in used:
            used.add(v)
            novel.append(v)
    d["novel"] = novel
    assert not set(novel) & made
    for s in range(8):
        tells, asks = forms(d, s)
        assert all(len(words(q.format(v="Zivek"))) <= 16 for q in tells + asks)
        assert not set(asks) & forbidden
    # Keep q, answer and control prompts for scoring only.
    evaluation = []
    for q in tests:
        row = {k: q[k] for k in ("q", "set", "answer", "words", "other_pattern_q", "other_subject_q")
               if k in q}
        if q.get("cat") in turns.FOLLOW:
            row["follow"] = turns.follow_q(q)
        evaluation.append(row)
    by_q = {q["q"]: q["words"] for q in d3.an.all_questions()}
    panels = dict(test=evaluation, known=sorted(ordinary_words),
                  session=[[q, by_q.get(q)] for q in rm.SESSION],
                  tail=[list(m.groups()) for m in aa.REC.finditer(held)],
                  legacy_value_overlap=sorted(held_values & ordinary_words),
                  made=sorted(made))
    for seed in (1, 2, 3):
        panels[str(seed)] = dict(short=short(f, tests, seed), long=cf3.plan(f, seed))
    WORK.mkdir(parents=True, exist_ok=True)
    save_json(WORK / "practice.json", d, compact=True)
    save_json(WORK / "panels.json", panels, compact=True)
    print("ordinary pairs, made types, D3 held types also in old text, tail pairs",
          len(records), len(novel), len(held_values & ordinary_words), len(panels["tail"]))


if __name__ == "__main__":
    main()
