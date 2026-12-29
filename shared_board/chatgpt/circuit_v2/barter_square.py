"""BARTER, frozen partial study. Compare four responses to two accounts and two questions.

No model imports, no decoding from saved states. With no argument only the
public, value-free tables are needed. A data root enables a private recount.
"""
from collections import Counter
import csv
from io import StringIO
from pathlib import Path
import stat
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import barter_partial as parent
from barter_counts import ACT, exam, pin, tidy, rows

STUDY = "bartersquare"
MATCHED = min(parent.CUT.values()) // 8 * 8
FACTORS = {"roles": ("giver", "receiver"), "operands": ("start", "amount"), "counts": ("left", "right")}
LEVELS = ("writer", "mixture", "emitted", "answer")
SHAPES = ("uniform", "question", "account", "opposite", "other")
EXPECTED = dict(roles="opposite", operands="question", counts="opposite")


def pattern(values):
    """Alphabet letters encode equality only, separately within each square."""
    keys = {}
    if len(values) != 4:
        raise ValueError("four cells required")
    return "".join(keys.setdefault(v, chr(97 + len(keys))) for v in values)


def shape(code):
    if pattern(code) != code:
        raise ValueError("noncanonical equality pattern")
    return {"aaaa": "uniform", "abab": "question", "aabb": "account",
            "abba": "opposite"}.get(code, "other")


def mask(bs):
    return sum(int(test) << i for i, test in enumerate(bs))


def regular(path):
    for p in reversed((path, *path.parents)):
        s = p.lstat()
        if (stat.S_ISLNK(s.st_mode) or getattr(s, "st_file_attributes", 0) & 0x441400):
            raise ValueError("Only ordinary local files are supported")
    if not stat.S_ISREG(s.st_mode):
        raise ValueError("Expected a file")
    return path


def saved(home, arm, cases, records):
    folder = home / "v2barter30" / "1" / arm / "answers"
    cfg = parent.signed(regular(folder / "model.json"))["proof"]
    assert cfg["arm"] == arm and cfg["seed"] == 1 and cfg["deck"] == parent.TARGET
    assert cfg["runner"] == parent.digest(Path(__file__).with_name("barter_run.py").resolve())
    result = []
    for u, r in zip(cases, records, strict=True):
        name = "_".join(map(str, exam.key(u))) + "_exam.json"
        visit = parent.signed(regular(folder / name))
        doc = visit["proof"]
        assert r["arm"] == arm and r["model"] == cfg["model"] and doc["source"] == pin(cfg)
        assert r["visit"] == visit["digest"] and r["case"] == doc["case"] == pin(u)
        assert r["state"] == doc["data"]["saved"]
        log = doc["data"]["log"]
        for k, message in zip(ACT, u["questions"], strict=True):
            s = log[k]
            assert s["query"] == pin(message) and s["ended"] and not s["bad"]
            assert s["ids"] == s["attempt"] and s["ids"][-1] == 3 and (s["ids"][0] == 3) == (k == "silent")
            if k != "silent":
                assert s["before"] == log["silent"]["after"]
        result.append(log)
    return result


def describe(pair, logs, factor, fields):
    given = [log[k] for log in logs for k in fields]
    targets = [tidy(u["answers"][ACT.index(k)]) for u in pair for k in fields]
    assert shape(pattern(targets)) == EXPECTED[factor]
    strings = [tidy(r["text"]) for r in given]
    raw, mix, out = [[v[k][0] for v in given] for k in ("solo", "attempt", "ids")]
    correct = mask(x == y for x, y in zip(strings, targets, strict=True))
    member = mask(x in targets for x in strings)
    inputs = {str(pair[0][k]) for k in ("n", "k")}
    return dict(writer=pattern(raw), mixture=pattern(mix), emitted=pattern(out),
                answer=pattern(strings), correct=correct, member=member,
                operand=mask(x in inputs for x in strings) if factor == "counts" else 0,
                altered=mask(x != y for x, y in zip(raw, mix, strict=True)))


def read_partial():
    assert MATCHED == 176 and exam.audit() == parent.TARGET
    earlier = list(rows("items", parent.STUDY))
    assert parent.aggregate(earlier) == list(rows("summary", parent.STUDY))
    return {arm: [r for r in earlier if r["arm"] == arm][:MATCHED] for arm in parent.CUT}


def squares(home, earlier):
    cases = exam.all_cases()[:MATCHED]
    for arm, records in earlier.items():
        logs = saved(home, arm, cases, records)
        for i in range(0, MATCHED, 2):
            pair = cases[i:i+2]
            assert pair[0]["questions"][1:] == pair[1]["questions"][1:]
            assert [u["rev"] for u in pair] == [0, 1]
            for factor, fields in FACTORS.items():
                cell = describe(pair, logs[i:i+2], factor, fields)
                yield dict(arm=arm, pair=i//2, factor=factor,
                           visits=pin([r["visit"] for r in records[i:i+2]]), **cell)


def verify(cell, earlier):
    i = 2 * cell["pair"]
    a, b = earlier[cell["arm"]][i:i+2]
    assert cell["visits"] == pin([a["visit"], b["visit"]])
    assert all(not r["bad"] and not r["latequiet"] and not r["truncated"] for r in (a, b))
    factor = cell["factor"]
    for k in LEVELS:
        shape(cell[k])
    assert cell["emitted"] == cell["mixture"]
    assert all(0 <= cell[k] < 16 for k in ("correct", "member", "operand", "altered"))
    assert cell["correct"] & ~cell["member"] == 0
    for i in range(4):
        for j in range(i):
            if cell["answer"][i] == cell["answer"][j]:
                assert (cell["operand"] >> i) & 1 == (cell["operand"] >> j) & 1
            if not cell["altered"] & ((1 << i) | (1 << j)):
                assert (cell["writer"][i] == cell["writer"][j]) == (cell["mixture"][i] == cell["mixture"][j])
    assert cell["altered"] or cell["writer"] == cell["mixture"]
    labels = "abab" if factor == "operands" else "abba"
    assigned = {}
    for j, value in enumerate(cell["answer"]):
        bit = 1 << j
        role = None
        if bit & cell["member"]:
            role = labels[j] if bit & cell["correct"] else ("a" if labels[j] == "b" else "b")
        assert assigned.setdefault(value, role) == role
    for role in ("a", "b"):
        assert sum(x == role for x in assigned.values()) <= 1
    for j, r in enumerate((a, b)):
        v = (cell["correct"] >> (j*2)) & 3
        in_pair = (cell["member"] >> (j*2)) & 3
        assert int(v == 3) == r[factor]
        if factor == "counts":
            assert v == r["left"] + 2*r["right"]
            assert in_pair.bit_count() - v.bit_count() == r["opposite"]
            assert int(cell["answer"][2*j] == cell["answer"][2*j+1]) == r["same_amount"]
        else:
            assert cell["operand"] == 0


def aggregate(data, earlier):
    lookup = {(r["arm"], r["pair"], r["factor"]): r for r in data}
    expected = {(a, p, f) for a in earlier for p in range(MATCHED // 2) for f in FACTORS}
    assert set(lookup) == expected and len(lookup) == len(data)
    for r in data:
        verify(r, earlier)
    for arm in earlier:
        groups = [(k, range(start, end)) for k, start, end in
                  (("familiar", 0, 48), ("recast", 48, 88), ("matched", 0, 88))]
        for panel, ids in groups:
            for name in FACTORS:
                goal = EXPECTED[name]
                values = [lookup[arm, i, name] for i in ids]
                before = [lookup["balanced", i, name] for i in ids]
                ready = [lookup[arm, i, "roles"]["correct"] == lookup[arm, i, "operands"]["correct"] == 15
                         for i in ids]
                for key in LEVELS:
                    counts = Counter(shape(q[key]) for q in values)
                    good = [shape(q[key]) == goal for q in values]
                    base = [shape(q[key]) == goal for q in before]
                    solo = [shape(q["writer"]) == goal for q in values]
                    row = dict(arm=arm, panel=panel, factor=name, level=key, n=len(ids),
                               **{k: counts[k] for k in SHAPES},
                               gained=sum(b and not a for a, b in zip(base, good)),
                               lost=sum(a and not b for a, b in zip(base, good)),
                               gained_from_writer=sum(b and not a for a, b in zip(solo, good)),
                               lost_from_writer=sum(a and not b for a, b in zip(solo, good)),
                               both_ready=sum(ready), ready_pattern=sum(a and b for a, b in zip(ready, good)),
                               changed_by_mix=sum(q["altered"].bit_count() for q in values))
                    # Scores are for complete emitted strings only. A first piece
                    # can be shared by two distinct numerals or names.
                    if key == "answer":
                        row.update(correct=sum(q["correct"].bit_count() for q in values),
                                   all_correct=sum(q["correct"] == 15 for q in values),
                                   repaired=sum(a["correct"] != 15 and b["correct"] == 15
                                                for a, b in zip(before, values)),
                                   spoiled=sum(a["correct"] == 15 and b["correct"] != 15
                                               for a, b in zip(before, values)),
                                   outside=sum(4 - q["member"].bit_count() for q in values),
                                   none_present=sum(not q["member"] for q in values),
                                   operand_repeats=sum(q["operand"].bit_count() for q in values),
                                   outside_operands=sum((q["operand"] & ~q["member"]).bit_count() for q in values))
                    else:
                        row.update(dict.fromkeys(("correct", "all_correct", "repaired", "spoiled", "outside",
                                                  "none_present", "operand_repeats", "outside_operands"), ""))
                    yield row


def additional(data):
    """Derived counts from the public equality patterns, including both two-way switches."""
    cells = {(q["arm"], q["pair"], q["factor"]): q for q in data}
    for arm in parent.CUT:
        for panel, ids in (("familiar", range(48)), ("recast", range(48, 88)), ("matched", range(88))):
            ready = [i for i in ids if all(cells[arm, i, k]["correct"] == 15 for k in ("roles", "operands"))]
            for subset, selected in (("all", ids), ("ready", ready)):
                for name in FACTORS:
                    v = [cells[arm, i, name] for i in selected]
                    for stage in LEVELS:
                        codes = [r[stage] for r in v]
                        yield dict(arm=arm, panel=panel, subset=subset, factor=name, stage=stage,
                                   n=len(v), constant=codes.count("aaaa"),
                                   change_question=sum((a != b) + (c != d) for a, b, c, d in codes),
                                   change_account=sum((a != c) + (b != d) for a, b, c, d in codes),
                                   final_in_set=sum(r["member"].bit_count() for r in v),
                                   final_all_in_set=sum(r["member"] == 15 for r in v),
                                   final_correct=sum(r["correct"].bit_count() for r in v),
                                   final_complete=sum(r["correct"] == 15 for r in v),
                                   first_changed=sum(r["altered"].bit_count() for r in v))


def store_new(kind, records):
    dst = Path(__file__).resolve().parent / "metrics" / (STUDY + "_" + kind + "_001.csv")
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=tuple(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    blob = buf.getvalue().encode("ascii")
    if dst.exists():
        assert regular(dst).read_bytes().replace(b"\r\n", b"\n") == blob
    else:
        with dst.open("xb") as f:
            f.write(blob)


def main():
    if not __debug__ or len(sys.argv) > 2:
        raise SystemExit("Use normal Python and optionally the original local data root")
    earlier = read_partial()
    if len(sys.argv) == 2:
        samples = list(squares(Path(sys.argv[1]).absolute(), earlier))
        result = list(aggregate(samples, earlier))
        store_new("patterns", samples)
        store_new("summary", result)
        store_new("switches", list(additional(samples)))
    cells = list(rows("patterns", STUDY))
    result = list(aggregate(cells, earlier))
    assert result == list(rows("summary", STUDY))
    assert list(additional(cells)) == list(rows("switches", STUDY))
    for r in result:
        if r["panel"] == "matched" and r["level"] in ("writer", "answer"):
            print(r["arm"], r["factor"], r["level"], *(r[k] for k in SHAPES),
                  "complete", r["all_correct"], "outside", r["outside"], "copies", r["outside_operands"])


if __name__ == "__main__":
    main()
