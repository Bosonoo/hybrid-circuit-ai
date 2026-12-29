import itertools
import unittest

import barter_square as probe
import barter_first as first


class SquareTest(unittest.TestCase):
    def test_four_cells(self):
        self.assertEqual(probe.shape(probe.pattern(["6"] * 4)), "uniform")
        self.assertEqual(probe.shape(probe.pattern(["5", "11", "11", "5"])), "opposite")
        self.assertEqual(probe.shape(probe.pattern(["5", "11", "5", "11"])), "question")
        self.assertEqual(probe.shape(probe.pattern(["5", "5", "11", "11"])), "account")
        self.assertEqual(probe.shape(probe.pattern(["5", "11", "7", "10"])), "other")
        with self.assertRaises(ValueError):
            probe.shape("bccb")

    def test_canonical_partitions(self):
        choices = set()
        for row in itertools.product(range(4), repeat=4):
            code = probe.pattern(row)
            choices.add(code)
            for i, j in itertools.combinations(range(4), 2):
                self.assertEqual(code[i] == code[j], row[i] == row[j])
            self.assertEqual(probe.pattern([f"x{4-n}" for n in row]), code)
        self.assertEqual(len(choices), 15)

    def test_same_pattern_different_correctness(self):
        pair = probe.exam.all_cases()[:2]
        def answer(text):
            return dict(solo=[1], attempt=[1], ids=[1], text=text)
        examples = [dict(left=answer(a), right=answer(b)) for a, b in (("5", "11"), ("11", "5"))]
        a = probe.describe(pair, examples, "counts", ("left", "right"))
        b = probe.describe(pair, list(reversed(examples)), "counts", ("left", "right"))
        self.assertEqual((a["answer"], b["answer"]), ("abba", "abba"))
        self.assertEqual((a["correct"], b["correct"]), (15, 0))
        self.assertEqual((a["member"], b["member"]), (15, 15))
        self.assertEqual(a["writer"], "aaaa")

    def test_interrupted_cut(self):
        earlier = probe.read_partial()
        data = list(probe.rows("patterns", probe.STUDY))
        self.assertEqual(len(data), 528)
        result = list(probe.aggregate(data, earlier))
        self.assertEqual(result, list(probe.rows("summary", probe.STUDY)))
        self.assertEqual(list(probe.additional(data)), list(probe.rows("switches", probe.STUDY)))
        self.assertEqual(sum(r["n"] for r in result if r["panel"] == "matched"
                             and r["level"] == "answer" and r["factor"] == "counts"), 176)
        fake = dict(data[0], visits="0" * 64)
        with self.assertRaises(AssertionError):
            probe.verify(fake, earlier)
        with self.assertRaises(AssertionError):
            list(probe.aggregate(data + data[:1], earlier))

    def test_first_different_piece(self):
        self.assertEqual(first.divergence([14, 3], [17, 3]), 0)
        self.assertEqual(first.divergence([14, 3], [14, 18, 3]), 1)
        with self.assertRaises(ValueError):
            first.divergence([14, 3], [14, 3])

    def test_first_choices(self):
        data = list(probe.rows("first", probe.STUDY))
        cells = list(probe.rows("patterns", probe.STUDY))
        groups = list(first.score(data, cells))
        self.assertEqual(groups, list(probe.rows("pieces", probe.STUDY)))
        x = first.transitions(data)
        a, b = (r for r in groups if r["panel"] == "matched")
        self.assertEqual(sum(x.values()), a["n"])
        counts, repairs = first.operations(data, cells)
        self.assertEqual(sum(repairs.values()), x["later", "exact"])
        for op in ("add", "subtract"):
            self.assertEqual(sum(counts[op, "digits", n] for n in (1, 2)), 176)
        for item in (a, b):
            for key, tag in (("first", "mix_right"), ("exact", "exact_ids")):
                self.assertEqual(sum(counts[item["arm"], op, key] for op in ("add", "subtract")), item[tag])
        self.assertEqual(sum(k for (s, t), k in x.items() if s != "first"), a["mix_right"])
        self.assertEqual(sum(k for (s, t), k in x.items() if t != "first"), b["mix_right"])
        self.assertEqual(sum(k for (s, t), k in x.items() if s == "exact"), a["exact_ids"])
        self.assertEqual(sum(k for (s, t), k in x.items() if t == "exact"), b["exact_ids"])
        with self.assertRaises(AssertionError):
            list(first.score(data[:-1], cells))
        bad = dict(data[0], mixture_right=15, mixture_eligible=0)
        with self.assertRaises(AssertionError):
            list(first.score([bad, *data[1:]], cells))

    def test_sensitivity(self):
        cells = list(probe.rows("patterns", probe.STUDY))
        for r in probe.additional(cells):
            self.assertTrue(0 <= r["change_question"] <= 2 * r["n"])
            self.assertTrue(0 <= r["change_account"] <= 2 * r["n"])
            self.assertTrue(0 <= r["final_correct"] <= r["final_in_set"] <= 4 * r["n"])
            self.assertLessEqual(r["final_complete"], r["final_all_in_set"])


if __name__ == "__main__":
    unittest.main()
