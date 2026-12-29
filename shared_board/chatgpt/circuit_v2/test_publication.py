"""Small in-memory checks for the public Markdown report directory."""
import re
import unittest

import publication


class ReportDirectory(unittest.TestCase):
    def test_complete_without_repeating_existing_links(self):
        earlier = ["[topic guide](README.md)", "| [LONG](LONG.md) | [OLD](OLD.md#start) |",
                   "| [SHORT](SHORT.md) | [LONG](LONG.md) |"]
        names = ["README.md", "LONG.md", "OLD.md", "SHORT.md", "tiny_b.md", "TINY.md", "ZED.md"]
        headings = dict.fromkeys(names, "An unfinished comparison")
        section = publication.other_reports(earlier, headings)
        added = re.findall(r"\]\(([^)]+)\)", "\n".join(section))
        self.assertEqual(added, ["TINY.md", "tiny_b.md", "ZED.md"])
        self.assertEqual(set(added) | set(names[:4]), set(names))
        self.assertNotIn("V2TINY", "\n".join(section))
        self.assertEqual(section, publication.other_reports(earlier, dict(reversed(headings.items()))))

    def test_title_cannot_add_another_link_or_column(self):
        title = "When [one](other.md) | two < three & four"
        row = publication.other_reports([], {"notes.md": title})[-1]
        self.assertEqual(row.count("]("), 1)
        self.assertEqual(row.count("|"), 3)
        self.assertIn("&#124; two &lt; three &amp; four", row)


if __name__ == "__main__":
    unittest.main()
