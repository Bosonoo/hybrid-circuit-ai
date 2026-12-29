"""Offline fixtures for the public report navigation check."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_links import examine, headings, snapshot


class ReportLinks(unittest.TestCase):
    def check(self, lines):
        docs = {
            "project/A.md": lines,
            "project/B.md": ["# Twin", "## Twin", "## Lamp & door"],
            "README.md": ["# Parent"],
        }
        return examine(set(docs) | {"project/metrics/one.csv", "project/data one.csv"}, docs)

    def test_nested_targets(self):
        counts, errors = self.check([
            "[up](../README.md) [directory](metrics/) [source](data%20one.csv)",
            "[first](B.md?plain=1#L1-L3) [single](B.md#L3)",
            "[second](B.md#twin-1) [symbol](B.md#lamp--door)",
            "## Here", "[same](#here) [outside](https://example.org/) [host](//example.org/)",
        ])
        self.assertFalse(errors)
        self.assertEqual(counts, dict(reports=3, local=8, external_skipped=2,
                                      directories=1, line_ranges=2, headings=3))

    def test_line_order_case_and_missing(self):
        urls = ["b.md", "gone.md", "B.md#L4", "B.md#L3-L1", "B.md#L0",
                "B.md#L1-2", "B.md#missing", "metrics/one.csv#L1"]
        counts, errors = self.check([f"[bad]({url})" for url in urls])
        self.assertEqual(counts["local"], len(urls))
        self.assertEqual([(p, i, u) for p, i, u, _ in errors],
                         [("project/A.md", i, u) for i, u in enumerate(urls, 1)])

    def test_examples(self):
        tick = "\x60"
        counts, errors = self.check([
            f"{tick}p[j](x){tick} [{tick}real{tick}](B.md)",
            f"{tick*2} [bad](bad.md) {tick*2}",
            tick*4 + "sh", "[ignored](bad.md)", tick*3, "[ignored](bad.md)", tick*4,
            "~~~", "# Hidden", "[ignored](bad.md)", "~~~", "[missing](#hidden)",
        ])
        self.assertEqual(counts["local"], 2)
        self.assertEqual([e[:3] for e in errors], [("project/A.md", 12, "#hidden")])

    def test_duplicate_fragments(self):
        self.assertEqual(headings(["# Page", "# Page", "## Page-1", "## Page"]),
                         {"page", "page-1", "page-1-1", "page-2"})

    def test_ref_scoping(self):
        for ref in ("HEAD~", "--all", "master", "a"*41):
            with self.assertRaises(ValueError):
                snapshot(ref)


if __name__ == "__main__":
    unittest.main()
