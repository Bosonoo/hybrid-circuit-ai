"""Structural tests of the finite control. No trained sweeps needed."""
import copy
from collections import defaultdict
from itertools import permutations
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridgecode_count as study
import bridgecode_identify as stats
import writeback_cases as c


def sample(offset):
    services, first = [], []
    for j, b in c.exams()["onward"]:
        s = c.HELD[b][1]
        first.append(j)
        services.append((s, [c.TABLE[(d+offset) % 23, s] for d in range(23)]))
    return services, first


class Check(unittest.TestCase):
    def test_shards(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        sample = [dict(seed=str(i)) for i in (1, 2, 3)]
        with TemporaryDirectory() as d, patch.object(study.r, "ROOT", Path(d)):
            Path(d, "inkrelay_items_001.csv").write_bytes(b"foreign")
            study.table("items", sample, 2, True)
            study.table("items", sample, 2, False)
            self.assertEqual(study.r.rows("items", "bridgecode"), sample)
            with self.assertRaises(AssertionError):
                study.table("items", sample[::-1], 2, True)
            Path(d, "bridgecode_items_003.csv").write_bytes(b"extra")
            with self.assertRaises(AssertionError):
                study.table("items", sample, 2, False)

    def test_runner_up(self):
        rng = random.Random(835084)
        for n in range(2, 8):
            for width in (1, 2, 7, 53):
                m = [[rng.randrange(width) for _ in range(n)] for _ in range(n)]
                wins = sorted(((stats.value(m, p), p) for p in permutations(range(n))), reverse=True)
                best, rivals, gap = stats.identify(m)
                self.assertEqual(best[0], wins[0][0])
                self.assertEqual(gap, wins[0][0] - wins[1][0])
                with self.assertRaises(AssertionError):
                    wrong = copy.deepcopy(rivals)
                    wrong[0][1][0] = best[1][0]
                    stats.verify(m, best, wrong)

    def test_corrupted_price(self):
        best, rivals, _ = stats.identify([[9, 1], [1, 8]])
        rivals[0][2][0] += 1
        with self.assertRaises(AssertionError):
            stats.verify([[9, 1], [1, 8]], best, rivals)

    def test_order(self):
        for delta, arm in enumerate(("mapped", "rotated")):
            data, queries = sample(delta)
            fields = dict(seed=1, arm=arm, channel="there", stage="complete")
            out, reverse = defaultdict(list), defaultdict(list)
            row = study.results(fields, data, queries, out)
            study.results(fields, data[::-1], queries[::-1], reverse)
            self.assertEqual(out, reverse)
            self.assertEqual(row["best"], 6210)
            self.assertEqual(row["recovered"], 23)
            self.assertEqual(row["direct"], 6210*(1-delta))
            self.assertEqual(row["pass_check"], 1)
            self.assertEqual(row["reserved_given"], 1722)
            self.assertTrue(all(v["given"] == 23 for v in out["widths"]))

    def test_reserved(self):
        data, queries = sample(1)
        hidden = stats.part_table("practice")
        altered = [(s, [y if (c.UNDO[y, s], s) in hidden else -2 for y in vals]) for s, vals in data]
        results = []
        for d in (data, altered):
            out = defaultdict(list)
            row = study.results(dict(seed=1, arm="rotated", channel="there", stage="complete"),
                                d, queries, out)
            results.append([out["practice"], row["pass_check"]])
        self.assertEqual(results[0][0], results[1][0])
        self.assertEqual([v[1] for v in results], [1, 0])

    def test_flat(self):
        data, queries = sample(0)
        entries = [(s, [vals[0]]*23) for s, vals in data]
        out = defaultdict(list)
        row = study.results(dict(seed=1, arm="average", channel="there", stage="complete"),
                            entries, queries, out)
        self.assertEqual(row["pass_check"], 1)
        self.assertEqual(row["gap"], 0)
        self.assertEqual(row["local"], 270)
        self.assertEqual(row["one"], 270)
        self.assertEqual(row["best"], 270)
        self.assertTrue(all(x["best"] == 1 for x in out["widths"]))

    def test_equalities(self):
        trial = dict(state="0"*64, trigger="0"*23, raw_id="0"*23, allowed_id="0"*23,
                     tape_id="0"*23, unmasked="5"*23, permitted="5"*23, complete="5"*23)
        a = {arm: {k: [trial.copy() for _ in range(270)] for k in study.CHANNELS} for arm in study.ARMS}
        output = defaultdict(list)
        study.similarity(a, 1, output)
        self.assertTrue(all(v["raw_id"] == 6210 for v in output["equality"]))
        a["mapped"]["take"][0]["permitted"] = "7"*23
        with self.assertRaises(AssertionError):
            study.similarity(a, 1, output)


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    unittest.main()
