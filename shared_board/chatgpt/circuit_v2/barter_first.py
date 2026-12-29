"""BARTER. Check whether the tokenisation itself collapses opposite first answers.

A local data root requires the registered tokenizer only. All downstream
calculations use anonymous correctness masks and the earlier public patterns.
"""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import barter_square as sq
from barter_counts import exam, rows, pin
from brocade_verify import Lexicon


def divergence(a, b):
    """Return the first different piece, allowing the first stop to distinguish lengths."""
    for j, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return j
    raise ValueError("no distinguishable target through first stop")


def audit_vocab(home):
    sq.regular(home / "v2books" / "edition1" / "alphabet.json")
    sq.regular(home / "v2seafoldcourse1" / "queries.json")
    lex = Lexicon(home, 1)
    enc = {k: (*lex.ids(str(k)), 3) for k in range(1, 28)}
    for tag, pairs in (("practice", exam.w.PRACTICE), ("held", exam.w.HOLD)):
        print(tag, len(pairs), "first different position (zero-based)",
              sorted(Counter(divergence(enc[n-k], enc[n+k]) for n, k in pairs).items()))
    return enc


def collect(home, earlier):
    enc = audit_vocab(home)
    cases = exam.all_cases()[:sq.MATCHED]
    for arm, records in earlier.items():
        logs = sq.saved(home, arm, cases, records)
        for i in range(0, sq.MATCHED, 2):
            expected = [enc[int(v)] for u in cases[i:i+2] for v in u["answers"][-2:]]
            first = [v[0] for v in expected]
            assert sq.pattern(first) == "abba"
            actual = [r[k] for r in logs[i:i+2] for k in sq.FACTORS["counts"]]
            result = dict(arm=arm, pair=i//2, visits=pin([v["visit"] for v in records[i:i+2]]))
            for name, key in (("writer", "solo"), ("mixture", "attempt")):
                top = [v[key][0] for v in actual]
                result[name + "_right"] = sq.mask(x == y for x, y in zip(top, first))
                result[name + "_eligible"] = sq.mask(x in first for x in top)
            result["exact_ids"] = sq.mask(tuple(v["ids"]) == y for v, y in zip(actual, expected))
            yield result


def verify(row, cell):
    assert cell["visits"] == row["visits"] and cell["factor"] == "counts"
    assert 0 <= row["exact_ids"] <= 15
    assert row["exact_ids"] & ~(row["mixture_right"] & cell["correct"]) == 0
    for stage in ("writer", "mixture"):
        right, known = row[stage + "_right"], row[stage + "_eligible"]
        assert 0 <= right <= 15 and 0 <= known <= 15 and not right & ~known
        matched = {}
        for j, token in enumerate(cell[stage]):
            b = 1 << j
            answer = "abba"[j] if right & b else "baab"[j] if known & b else "-"
            assert matched.setdefault(token, answer) == answer
        for label in "ab":
            assert sum(v == label for v in matched.values()) <= 1
    for suffix in ("_right", "_eligible"):
        assert not (row["writer" + suffix] ^ row["mixture" + suffix]) & ~cell["altered"]


def score(items, cells):
    aligned = {(r["arm"], r["pair"]): r for r in cells if r["factor"] == "counts"}
    assert len(aligned) == len(items) == 176 and set(aligned) == {(r["arm"], r["pair"]) for r in items}
    for r in items:
        verify(r, aligned[r["arm"], r["pair"]])
    for arm in sq.parent.CUT:
        for name, lo, hi in (("familiar", 0, 48), ("recast", 48, 88), ("matched", 0, 88)):
            matched = [r for r in items if r["arm"] == arm and lo <= r["pair"] < hi]
            def count(fn):
                return sum(fn(r).bit_count() for r in matched)
            def correct(r):
                return aligned[arm, r["pair"]]["correct"]
            yield dict(arm=arm, panel=name, n=len(matched)*4,
                       writer_right=count(lambda r: r["writer_right"]),
                       mix_right=count(lambda r: r["mixture_right"]),
                       writer_feasible=count(lambda r: r["writer_eligible"]),
                       mix_feasible=count(lambda r: r["mixture_eligible"]),
                       repaired=count(lambda r: r["mixture_right"] & ~r["writer_right"]),
                       spoiled=count(lambda r: r["writer_right"] & ~r["mixture_right"]),
                       right_then_incorrect=count(lambda r: r["mixture_right"] & ~correct(r)),
                       incorrect_then_right=count(lambda r: correct(r) & ~r["mixture_right"]),
                       exact_ids=count(lambda r: r["exact_ids"]), exact_answer=count(correct))


def operations(items, cells):
    """Condition the public recount on giver, receiver, length and invariant answers."""
    table = {(r["arm"], r["pair"]): r for r in items}
    choices = {(r["arm"], r["pair"]): r["answer"] for r in cells if r["factor"] == "counts"}
    events = exam.all_cases()
    counts, repairs = Counter(), Counter()
    for j in range(88):
        a, b = table["balanced", j], table["fork", j]
        for i in range(4):
            world = events[2*j + i//2]
            n, k = world["n"], world["k"]
            target = world["answers"][5 + i%2]
            add = i in (1, 2)
            assert int(target) == (n + k if add else n - k)
            bit = 1 << i
            op = "add" if add else "subtract"
            counts[op, "digits", len(target)] += 1
            for row in (a, b):
                arm = row["arm"]
                counts[arm, op, "first"] += bool(row["mixture_right"] & bit)
                if row["exact_ids"] & bit:
                    counts[arm, op, "exact"] += 1
                    if choices[arm, j] == "aaaa":
                        counts[arm, op, "uniform"] += 1
            if b["exact_ids"] & bit and a["mixture_right"] & bit and not a["exact_ids"] & bit:
                repairs[op, int(target), choices["fork", j] == "aaaa"] += 1
    return counts, repairs


def transitions(items):
    """Same numeric question across courses. Earlier or later refers to error position."""
    def outcome(row, idx):
        bit = 1 << idx
        if row["exact_ids"] & bit:
            return "exact"
        return "later" if row["mixture_right"] & bit else "first"

    by_key = {(r["arm"], r["pair"]): r for r in items}
    return Counter((outcome(by_key["balanced", j], i), outcome(by_key["fork", j], i))
                   for j in range(88) for i in range(4))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        raise SystemExit("Use normal Python, optionally with the original local data root")
    inputs = sq.read_partial()
    cells = list(rows("patterns", sq.STUDY))
    assert list(sq.aggregate(cells, inputs)) == list(rows("summary", sq.STUDY))
    if len(sys.argv) > 1:
        records = list(collect(Path(sys.argv[1]).absolute(), inputs))
        summary = list(score(records, cells))
        sq.store_new("first", records)
        sq.store_new("pieces", summary)
    checked = list(rows("first", sq.STUDY))
    results = list(score(checked, cells))
    assert results == list(rows("pieces", sq.STUDY))
    assert all(r["exact_ids"] == r["exact_answer"] for r in results)
    print("Balanced to Fork", transitions(checked))
    print("Operation and repaired endings", operations(checked, cells))
    for r in results:
        if r["panel"] == "matched":
            print(r)
