"""Read-only BARTER analysis. Compare role reversals with and without a name-order change.

Input is the public, anonymous answer masks. An out-of-set answer is never
treated as a vote for either side or as equal to any other out-of-set answer.
"""
from collections import Counter
from pathlib import Path
import re
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import barter_square as sq
from barter_counts import exam, rows

# Bits in a block of 16 replies to the same situation: introduction order,
# transfer formulation, giver on the examiner's roster and question.
CHANGES = {"intro": 8, "form": 4, "reverse": 2, "fixed_order": 6, "ask": 1}
KINDS = ("role", "inverted", "first_in_transfer", "second_in_transfer",
         "same_person", "form_only", "other", "outside")


def expected(factor, i):
    if factor not in sq.FACTORS or not 0 <= i < 16:
        raise ValueError((factor, i))
    q = i & 1
    return q if factor == "operands" else q ^ ((i >> 1) & 1)


def decode(factor, cases, correct, member):
    """Recover only match / other possible value / neither for a fixed presentation."""
    if not (0 <= correct <= 15 and 0 <= member <= 15 and not correct & ~member):
        raise ValueError("invalid answer masks")
    poss = [tuple(u["answers"][sq.ACT.index(k)] for k in sq.FACTORS[factor]) for u in cases]
    names = poss[0]
    if len(set(names)) != 2 or poss[1] != (names if factor == "operands" else names[::-1]):
        raise ValueError("bad opposite pair")
    return [None if not member & (1 << i) else expected(factor, i) ^ int(not (correct & (1 << i)))
            for i in range(4)]


def check_world(cases):
    panel, item = exam.key(cases[0])[:2]
    assert len(cases) == 8
    for j, u in enumerate(cases):
        first, form, rev = j >> 2, (j >> 1) & 1, j & 1
        assert exam.key(u) == (panel, item, first, form, rev)
        assert u["questions"][1:] == cases[0]["questions"][1:]
        assert u["people"] == cases[0]["people"]
        words = re.findall(r"[A-Za-z]+", u["questions"][0])
        order = [u["people"].index(w) for w in words if w in u["people"]]
        # This uses the actual order of both names in the text, independent of scoring.
        assert order == [first, 1-first, rev ^ form, 1-(rev ^ form)]
        assert u["answers"][1:3] == tuple(u["people"][rev ^ t] for t in (0, 1))
        assert u["answers"][3:5] == (str(u["n"]), str(u["k"]))
        assert u["answers"][5:7] == tuple(str(u["n"] + u["k"] * (1 if rev ^ t else -1))
                                             for t in (0, 1))
    return panel, item


def blocks(cells, cases):
    assert len(cases) == sq.MATCHED == 176
    groups = [cases[j:j+8] for j in range(0, len(cases), 8)]
    labels = [check_world(g) for g in groups]
    assert len(set(labels)) == len(labels) == 22
    result = {}
    for row in cells:
        arm, pair, factor = (row[k] for k in ("arm", "pair", "factor"))
        ix, view = divmod(pair, 4)
        key = (arm, *labels[ix], factor)
        parts = result.setdefault(key, {})
        assert view not in parts
        parts[view] = decode(factor, cases[2*pair:2*pair+2], row["correct"], row["member"])
    assert len(result) == 22 * 3 * 2
    return {k: tuple(x for v in range(4) for x in parts[v]) for k, parts in result.items()}


def paired(group, factor, change):
    """Two trials per comparison. No assumed independence across comparisons."""
    assert len(group) == 16
    toggle = CHANGES[change]
    for i in range(16):
        j = i ^ toggle
        if i >= j:
            continue
        a, b = group[i], group[j]
        x, y = expected(factor, i), expected(factor, j)
        yield (a == x, b == y, a is not None and b is not None, a == b, x != y)


def strategy(answers, q):
    """Within a fixed introduction and one question, vary form then giver."""
    assert len(answers) == 4 and q in (0, 1)
    if None in answers:
        return "outside"
    if any(v not in (0, 1) for v in answers):
        raise ValueError("expected a binary choice")
    rules = ((0 ^ q, 1 ^ q, 0 ^ q, 1 ^ q), (1 ^ q, 0 ^ q, 1 ^ q, 0 ^ q),
             (0, 1, 1, 0), (1, 0, 0, 1))
    for label, pattern in zip(KINDS, rules):
        if tuple(answers) == pattern:
            return label
    if len(set(answers)) == 1:
        return "same_person"
    if answers[0] == answers[1] and answers[2] == answers[3]:
        return "form_only"
    return "other"


def tabulate(sets):
    contrasts, names = [], []
    for arm in ("balanced", "fork"):
        for panel, count in (("familiar", 12), ("recast", 10), ("matched", 22)):
            keys = sorted((p,j) for a,p,j,k in sets if a == arm and k == "roles"
                          and panel in (p, "matched"))
            assert len(keys) == count
            def select(course, factor):
                return [sets[course,p,j,factor] for p,j in keys]
            for factor in sq.FACTORS:
                for change in CHANGES:
                    def score(course):
                        return [r for g in select(course, factor) for r in paired(g, factor, change)]
                    base, trials = score("balanced"), score(arm)
                    assert len({r[-1] for r in trials}) == 1 and len(trials) == count*8
                    now = [a and b for a,b,*_ in trials]
                    before = [a and b for a,b,*_ in base]
                    contrasts.append(dict(arm=arm, panel=panel, factor=factor, change=change,
                        needs_switch=int(trials[0][-1]), pairs=len(trials),
                        both=sum(now), one=sum(a != b for a,b,*_ in trials),
                        both_opposite=sum(ok and not a and not b for a,b,ok,_,_ in trials),
                        same_valid=sum(ok and same for _,_,ok,same,_ in trials),
                        switch_valid=sum(ok and not same for _,_,ok,same,_ in trials),
                        outside=sum(not ok for _,_,ok,_,_ in trials),
                        repaired=sum(a and not b for a,b in zip(now,before,strict=True)),
                        spoiled=sum(b and not a for a,b in zip(now,before,strict=True))))
            role = select(arm,"roles")
            for q, query in enumerate(("giver", "receiver")):
                groups = [strategy(g[8*f+q:8*(f+1):2],q) for g in role for f in (0,1)]
                summary = Counter(groups)
                assert sum(summary.values()) == 2*count
                names.append(dict(arm=arm,panel=panel,query=query,groups=len(groups),
                    **{k:summary[k] for k in KINDS},
                    role_both_intros=sum(a == b == "role" for a,b in zip(groups[::2],groups[1::2])),
                    intro_order_only=sum(g[q::2] in ((0,)*4+(1,)*4,(1,)*4+(0,)*4) for g in role)))
            complete = sum(all(y == expected("roles",i) for i,y in enumerate(g)) for g in role)
            for row in names[-2:]:
                row["both_queries_all_views"] = complete
    return contrasts, names


def crossed_results(sets):
    """Count both names AND both input amounts in both accounts before conditioning."""
    for arm in ("balanced", "fork"):
        for panel in ("familiar", "recast", "matched"):
            keys = sorted((p,j) for a,p,j,k in sets if a == arm and k == "roles" and panel in (p,"matched"))
            for change in ("reverse", "fixed_order"):
                stats = Counter()
                for p,j in keys:
                    g = {k:sets[arm,p,j,k] for k in sq.FACTORS}
                    for left in range(0,16,2):
                        right = left ^ CHANGES[change]
                        if right <= left:
                            continue
                        positions = (left, left+1, right, right+1)
                        ok = {k:[g[k][i] == expected(k,i) for i in positions] for k in sq.FACTORS}
                        roles, operands = all(ok["roles"]), all(ok["operands"])
                        ready = roles and operands
                        totals = ok["counts"]
                        person = sum(totals[q] and totals[q+2] for q in (0,1))
                        stats.update(groups=1, roles=int(roles), operands=int(operands),
                                     prerequisites=int(ready), one_person=person,
                                     one_person_ready=person*ready, exact_ready=sum(totals)*ready,
                                     all_counts=int(all(totals)), complete=int(ready and all(totals)))
                assert stats["groups"] == 4*len(keys)
                yield dict(arm=arm, panel=panel, change=change, **stats)


def check():
    data = list(rows("patterns",sq.STUDY))
    assert list(sq.aggregate(data,sq.read_partial())) == list(rows("summary",sq.STUDY))
    sets = blocks(data, exam.all_cases()[:sq.MATCHED])
    return (*tabulate(sets), list(crossed_results(sets)))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise SystemExit("python -I -B barter_framing.py [--write]")
    for suffix, result in zip(("framing","strategies","prerequisites"),check(),strict=True):
        if sys.argv[1:]:
            sq.store_new(suffix,result)
        assert result == list(rows(suffix,sq.STUDY))
        print(suffix, len(result), "rows matched")
        for r in result:
            if r["panel"] == "matched" and (suffix == "strategies" or r["change"] != "ask"):
                print(r)
