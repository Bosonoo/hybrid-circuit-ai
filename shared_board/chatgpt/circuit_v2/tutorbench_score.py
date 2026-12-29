"""Independent TUTORBENCH scoring. This module never imports the fitted teacher."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).absolute().parent))
import tutorbench_cases as c


def pass_one(reply, case):
    return int(reply["ended"] and not reply["bad"] and case.matches(reply["text"]))


def silent(reply):
    return int(reply["ids"] == [3] and reply["attempt"] == [3] and reply["ended"])


def summary(replies, split):
    cases = c.deck(split)
    assert len(cases) == len(replies) == 32
    success = [pass_one(r, q) for r, q in zip(replies, cases)]
    both = [x*y for x, y in zip(success[::2], success[1::2])]
    return dict(right=sum(success), count=sum(success[:24]), ordinary=sum(success[:8]),
                corrected=sum(success[8:16]), imagined=sum(success[16:24]), roles=sum(success[24:28]),
                colours=sum(success[28::2]), clarifications=sum(success[29::2]),
                opposed=sum(both[:8]), same=sum(both[8:12]), role_pairs=sum(both[12:14]),
                started=sum(r["ids"][0] != 3 for r in replies),
                raw_started=sum(r["attempt"][0] != 3 for r in replies),
                invalid=sum(r["bad"] > 0 for r in replies), caps=sum(not r["ended"] for r in replies))


def delta(one, other, split):
    cards = c.deck(split)
    assert len(one) == len(other) == len(cards)
    repaired, spoiled, same = 0, 0, 0
    for a, b, q in zip(one, other, cards):
        left, right = pass_one(a, q), pass_one(b, q)
        repaired += int(left < right)
        spoiled += int(left > right)
        same += int(a["ids"] == b["ids"])
    return dict(repairs=repaired, spoils=spoiled, unchanged=same)


def old(log):
    assert len(log) == len(c.PRIOR)
    bits = [int(c.prior_ok(k, key, reply)) for (k, _, key), reply in zip(c.PRIOR, log)]
    return dict(bits=bits, **{c.PRIOR[j][0]:sum(bits[j:j+2]) for j in range(0, len(bits), 2)})


def frozen(rows):
    assert [r["j"] for r in rows] == list(range(32))
    first = [r["first"] for r in rows]
    fresh = [r["fresh"] for r in rows]
    hints = {a:[r["branches"][a]["hint"] for r in rows] for a in c.ARMS}
    result = dict(initial=summary(first, "practice"), fresh=summary(fresh, "transfer"),
                  distinct=sum(x != y for x, y in zip(hints["live"], hints["yoked"])))
    for arm in c.ARMS:
        branches = [r["branches"][arm] for r in rows]
        result[arm] = dict(rejected=sum(b["raw_hint"] != b["hint"] for b in branches),
                           exact=sum(b["raw_hint"] == b["desired"] for b in branches),
                           words=sum(len(h.split()) for h in hints[arm]),
                           pieces=sum(b["tokens"] for b in branches),
                           unwanted=sum(1-silent(b["pause"]) for b in branches))
        for step, split, baseline in (("retry", "practice", first), ("delayed", "practice", first),
                                      ("changed", "transfer", fresh)):
            answers = [b[step] for b in branches]
            live = [r["branches"]["live"][step] for r in rows]
            result[arm][step] = dict(**summary(answers, split), **delta(baseline, answers, split),
                                     versus_live=delta(answers, live, split))
    return result
