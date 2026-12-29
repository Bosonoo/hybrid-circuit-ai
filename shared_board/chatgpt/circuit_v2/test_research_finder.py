"""Small offline tests. No access to a Git remote or actual research data."""
import base64
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import research_finder as finder


def entries(title, first=1, last=2):
    out = StringIO()
    rows = csv.writer(out)
    rows.writerow("ledger start end entry heading_ids body_ids".split())
    rows.writerow(("LEDGER.md", first, last, title, "", "V2A"))
    return out.getvalue().encode()


class FinderTest(unittest.TestCase):
    def test_finds_reports_when_heading_omits_study(self):
        title = "2026-12-29 12:00:00 UTC • Two checks"
        md = ("## " + title + "\n[linked](RETIME.md#gate) [older](short.md) "
              "[external](https://example.invalid/G.md) [missing](X.md)\n[after](B.md)\n")
        paths = {"LEDGER.md", "B.md", "RETIME.md", "short.md"}
        rows = finder.journal(entries(title), lambda _: md.encode(), paths)
        self.assertEqual(rows, [["LEDGER.md", 1, 2, "2026-12-29 12:00:00 UTC",
                                 "Two checks", "V2A", ["RETIME.md", "short.md"]]])

    def test_checks_ledger_and_range(self):
        for data in (entries("Edited"), entries("A", 1, 3), entries("A", 0, 1)):
            with self.assertRaises(ValueError):
                finder.journal(data, lambda _: b"## A\ntest", {"LEDGER.md"})

    def test_disallows_absolute_or_ambiguous_links(self):
        for path in ("https://example.invalid", "../file", "metrics//x", "x\\y", "/t", "a#b", "a?b"):
            with self.assertRaises(ValueError):
                finder.verify_path(path)
        finder.verify_path("metrics/example_01.csv")

    def test_embedded_text_cannot_escape(self):
        data = {"value": "</script><script>alert(1)</script>&\u2028"}
        self.assertEqual(json.loads(finder.safe_json(data)), data)
        html = finder.render(data).decode()
        self.assertEqual(html.count("</script>"), 1)
        script = html.split("<script>")[1].split("</script>")[0]
        digest = base64.b64encode(sha256(script.encode()).digest()).decode()
        self.assertIn("script-src 'sha256-" + digest + "'", html)
        self.assertIn("connect-src 'none'", html)
        self.assertIsNone(re.search(r"<(?:script|iframe)\s+src", html))

    def test_no_overwrite(self):
        with TemporaryDirectory() as d:
            target = Path(d, "guide.html")
            finder.write_new(target, b"first")
            with self.assertRaises(FileExistsError):
                finder.write_new(target, b"second")
            self.assertEqual(target.read_bytes(), b"first")

    def test_commit_reference(self):
        for bad in ("--help", "branch", "HEAD^", "0/../HEAD"):
            with self.assertRaises(ValueError):
                finder.snapshot(bad)


if __name__ == "__main__":
    unittest.main()
