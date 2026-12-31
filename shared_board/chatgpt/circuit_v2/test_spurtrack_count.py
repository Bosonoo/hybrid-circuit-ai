"""Control the SPURTRACK scores without the writer, adapter, GPU, or checkpoints."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spurtrack_count as test


def synthetic():
    # Every trial emits the right origin-dependent destination, with one intentional
    # error in the raw branch. The visible and implicit channels are distinct.
    for j, (a, b) in enumerate(test.MAIN):
        first = test.c.HELD[a]
        last = test.c.HELD[b]
        mate = test.c.HELD[test.MAIN[j ^ 1][1]]
        base = dict(j=j, state="a"*64, record="b"*64)
        old = dict(**base, first_i=a, next_i=b, start=first[0], middle=first[2], end=last[2],
                   first=first[2], there=last[2], take=last[2], live=last[2])
        now = dict(base)
        for prefix in test.METHODS:
            for k in test.NAMES:
                val = old[k] if k != "redirect" else mate[2]
                now[prefix+"_"+k] = -2 if prefix == "raw" and k == "there" else val
        yield j, old, now


class Checks(unittest.TestCase):
    def test_swapped(self):
        for j, old, now in synthetic():
            (flags, _), (raw, _) = test.details(now, old, {}, j)
            self.assertEqual((flags["all_forms"], raw["all_forms"], raw["all_take"]), (1, 0, 1))
            now["actual_redirect"] = now["actual_live"]
            (flags, _), _ = test.details(now, old, {}, j)
            self.assertEqual((flags["all_forms"], flags["common"], flags["old_destination"]), (0, 1, 1))
            old["first"] = -1
            with self.assertRaises(AssertionError):
                list(test.details(now, old, {}, j))

    def test_order(self):
        flags = [1, 0]*135
        even = [0, 1]*135
        bad = test.aggregate(True, flags, even)
        self.assertEqual((bad["both"], bad["repairs"], bad["neither"]), (0, 0, 135))
        gain = test.aggregate(False, flags, even)
        self.assertEqual((gain["both"], gain["repairs"], gain["spoils"]), (0, 135, 135))

    def test_exact_cutoffs(self):
        good = dict.fromkeys(("qualified", "rule_preserved", "conversational", "followup",
                              "report", "transfer", "earlier", "writing"), 1)
        m = dict(before=81, after=108, gain=27, repairs=27, spoils=0)
        stats = dict(there_pair=dict(before=100, both=95), live_pair=dict(before=100, both=95),
                     first_history=dict(before=270, both=257), all_there_pair=m, all_take_pair=m)
        self.assertEqual(test.gate(stats, good, [m])["combined"], 1)
        stats["first_history"]["both"] = 256
        self.assertEqual(test.gate(stats, good, [m])["primary"], 0)
        stats["first_history"]["both"] = 257
        self.assertEqual(test.gate(stats, good, [dict(spoils=1)])["combined"], 0)
        stats["all_there_pair"] = dict(m, before=82, gain=26)
        self.assertEqual(test.gate(stats, good, [m])["primary"], 0)

    def test_all_public_controls(self):
        from collections import defaultdict
        from copy import deepcopy
        records = defaultdict(list)
        # Structural rehearsal only. These are simulated decisions, never training
        # or experimental output. Supply no observer accuracy from a learned run.
        card = lambda j: test.r.stamp(j)
        for seed in test.SEEDS:
            for arm in test.ARMS:
                mark = dict(seed=seed, arm=arm)
                records["runs"].append(dict(**mark, parent=card(seed), whole=card(mark)))
                records["transfer"].append(dict(**mark, **dict.fromkeys(
                    ("qualified", "rule_preserved", "conversational", "followup",
                     "report", "transfer", "earlier", "writing"), 1)))
                records["writers"].append(dict(**mark, visit_complete=192, visit_unwanted=0, visit_attempts=384))
                for j in range(192):
                    records["visits"].append(dict(**mark, lead="self", j=j, service=j%2, flip=0,
                            part=0, index=j, format="known", success=1, wait=1))
                    records["ordinary"].append(dict(**mark, card=card(j), exact="11", quiet="01"))
                for j in range(24):
                    records["items"].append(dict(**mark, j=j//2, swap=j%2, both=1, unsolicited=0))
                for j in range(234):
                    records["fresh"].append(dict(**mark, j=j%78, form=str(j//78), quiet=1))
                seq = []
                for j, old, now in synthetic():
                    records["onward"].append(dict(**mark, **old, inter=0))
                    if arm == "agree":
                        now["actual_redirect"] = now["actual_live"]
                    item = dict(**mark, **now)
                    records["branches"].append(item)
                    seq.append([str(x) for x in item.values()])
                records["cost"].append(dict(**mark, outcomes=test.r.stamp(seq), running=12,
                                                    fit=6, size=234, exam=2, repeat=2))
        out = test.study(records)
        self.assertEqual(out, test.study(records, True))
        self.assertTrue(all(q["combined"] == int(q["mode"] == "actual") for q in out["decisions"]))
        changed = deepcopy(records)
        changed["branches"][0]["actual_live"] = -1
        with self.assertRaises(AssertionError):
            test.study(changed)
        records["ordinary"][192]["exact"] = "10"
        records["writers"][1].update(visit_complete=191, visit_unwanted=1)
        altered = test.study(records)
        self.assertFalse(altered["decisions"][0]["protected"])

    def test_files(self):
        tmp = [dict(i=str(j)) for j in range(1, 8)]
        with TemporaryDirectory() as d, patch.object(test.r, "ROOT", Path(d)):
            test.table("trials", tmp, 3, True)
            test.table("trials", tmp, 3, False)
            self.assertEqual(test.r.rows("trials", "spurtrack"), tmp)
            with self.assertRaises(AssertionError):
                test.table("trials", tmp[::-1], 3, True)


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    unittest.main()
