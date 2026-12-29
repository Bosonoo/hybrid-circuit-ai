"""Synthetic checks for the public source table audit."""
import unittest

import source_coverage as sc


def row(name="source_digests.json"):
    fields = dict.fromkeys(sc.FIELDS, "0")
    fields.update(table=name, listed="2", distinct_digests="1", original="1", same_bytes_elsewhere="1")
    return fields


def count(rows, sources):
    parts = [(r["table"], "", 2) for r in rows]
    return sc.audit(rows, parts, lambda name, digest: sources[name])


class Coverage(unittest.TestCase):
    def setUp(self):
        self.rows = [row(), row("supplement_inputs_01.json")]
        self.sources = {r["table"]: {f"example/{i}a.json": "a"*64,
                                     f"example/{i}b.json": "a"*64}
                        for i, r in enumerate(self.rows)}

    def test_same_bytes_at_different_names(self):
        paths, distinct, totals, groups = count(self.rows, self.sources)
        self.assertEqual((paths, distinct), (4, 1))
        self.assertEqual(totals["same_bytes_elsewhere"], 2)
        self.assertEqual(groups["supplement"]["original"], 1)

    def test_repeated_names(self):
        self.sources[self.rows[1]["table"]] = self.sources[self.rows[0]["table"]]
        with self.assertRaisesRegex(ValueError, "Repeated record"):
            count(self.rows, self.sources)

    def test_wrong_counts(self):
        for field, value in [("original", "-1"), ("original", "2"),
                             ("distinct_digests", "2"), ("known_missing", "")]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                count([dict(row(), **{field: value})], self.sources)

    def test_invalid_key_or_digest(self):
        for name, value in [("../example.json", "b"*64), ("ok.json", "b"*63)]:
            with self.assertRaises(ValueError):
                list(sc.entries({name: value}, 1))

    def test_wrong_table_or_missing_row(self):
        with self.assertRaises(ValueError):
            sc.tally(row(), "other.json", 2, 1)
        with self.assertRaises(ValueError):
            sc.audit([], [("source_digests.json", "", 2)], lambda *args: {})


if __name__ == "__main__":
    unittest.main()
