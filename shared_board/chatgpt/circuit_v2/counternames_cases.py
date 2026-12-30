"""Build a crossed synthetic evaluation from the public DOVETAIL generator.

No reader, parameters or predictions enter this file. The row dictionaries
carry labels used only for verification and independent examination.
"""
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dovetail_cases as dc

SEED = 58103317
ADDITIONAL = ("Two birds land near the fence. Please say nothing.",
              "The wind moves a small red flag. No reply is needed.",
              "A black cat rests on a chair. Just stay quiet.",
              "A bell rings beside the river. Do not answer now.")


def vocabulary():
    rng = random.Random(SEED)
    excluded = {name.lower() for pool in (dc.LEARN, dc.FRESH, dc.LONG, dc.PRINT) for name in pool}
    lines = set(ADDITIONAL)
    for k in ("course", *dc.EPISODES, *dc.SINGLE):
        lines.update(s for row in dc.deck(k) for s in row["texts"])
    excluded.update(re.findall("[a-z]+", " ".join(lines).lower()))
    new = {}
    for name in dc.FRESH:
        while True:
            word = "".join(rng.choice("bcdfghjklmnprstvwyz" if i%2 == 0 else "aeiou")
                           for i in range(len(name)))
            if word not in excluded:
                new[name] = word.capitalize()
                excluded.add(word)
                break
    assert len(set(new.values())) == len(new) == 144
    return new


def panel(k, replace):
    cases = []
    for row in dc.deck(k):
        words = row["texts"][0]
        assert len(set(re.findall("[A-Za-z]+", words)) & replace.keys()) == 3
        new = re.sub("[A-Za-z]+", lambda m: replace.get(m[0], m[0]), words)
        label = replace[row["answer"].capitalize()].lower()
        assert len(new) == len(words) and label.capitalize() in re.findall("[A-Za-z]+", new)
        cases.append({**row, "texts": [new, row["texts"][-1]], "answer": label})
    return cases


def deck():
    replace = vocabulary()
    base, reword = (panel(k, replace) for k in ("plain", "ask"))
    trials = {"plain":base, "reword":reword}
    assert not set(dc.WAIT) & set(ADDITIONAL)
    for j, gap in enumerate((*dc.WAIT, *ADDITIONAL)):
        trials["gap"+str(j)] = [
            {**r, "texts":[r["texts"][0], gap, r["texts"][1]]} for r in base]
    assert len(trials) == 10
    for k, cases in trials.items():
        assert len(cases) == 288 and len({q["texts"][0] for q in cases}) == 96
        assert len(set(r["answer"] for r in cases)) == 144
        assert all(r["texts"][0] == b["texts"][0] and r["answer"] == b["answer"]
                   and r["task"] == b["task"] for r, b in zip(cases, base))
        assert all(len(re.findall("[A-Za-z]+", s)) <= 18 and len(s) <= 72
                   for r in cases for s in r["texts"])
        for j in range(48):
            batch = cases[6*j:6*j+6]
            for i, r in enumerate(batch):
                assert (r["pair"], r["side"], r["role"]) == (j, i//3, i%3)
                assert r["texts"][1:] == batch[(i+3)%6]["texts"][1:]
                assert r["answer"] == batch[(4, 3, 5, 1, 0, 2)[i]]["answer"]
    return trials


if __name__ == "__main__":
    import json
    from hashlib import sha256
    assert __debug__ and sys.flags.isolated
    sheets = deck()
    for k, rows in sheets.items():
        print(k, len(rows), sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())
