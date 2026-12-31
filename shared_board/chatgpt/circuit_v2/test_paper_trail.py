"""Tests for the separate report inventory. Run with python -I -B -S."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_trail as pt

OID = "f" * 40
EMPTY = "0" * 40
HEADER = "path,bytes,git_blob,sha256\n"
ENTRY = "W/main.tex,41," + OID + "," + "c" * 64 + "\n"


class ReportInventory(unittest.TestCase):
    def test_coverage(self):
        files = {pt.MANIFEST: (123, OID), "W/main.tex": (41, OID)}
        with patch.object(pt, "batch", return_value={OID: (HEADER + ENTRY).encode()}):
            pt.listed_reports(files)
            for bad in ({"W/main.tex": (41, OID)}, {pt.MANIFEST: (123, OID)},
                        {**files, "W/new.pdf": (10, OID)},
                        {**files, "W/main.tex": (40, OID)},
                        {**files, "W/main.tex": (41, "a" * 40)}):
                with self.assertRaises(ValueError):
                    pt.listed_reports(bad)

    def test_malformed(self):
        for s in ("", ENTRY, HEADER + ENTRY + ENTRY,
                  HEADER + ENTRY.replace("W/main.tex", pt.MANIFEST),
                  HEADER + ENTRY.replace(OID, "f"),
                  HEADER + ENTRY.replace("c" * 64, "c")):
            with self.assertRaises(ValueError):
                pt.report_list(s.encode())

    def test_scopes(self):
        def change(name, mode="100644"):
            record = f":000000 {mode} {EMPTY} {OID} A\0{name}\0"
            with patch.object(pt, "git", return_value=record.encode()):
                return list(pt.changes("old", "new"))
        for group, prefix in (("report", pt.REPORTS), ("study", pt.PREFIX)):
            self.assertEqual(change(prefix + "FILE"), [(group, "FILE", EMPTY, OID, "A")])
        for name in ("README.md", "Research Reports-old/X", "shared_board/reports/X"):
            with self.assertRaises(RuntimeError):
                change(name)
        with self.assertRaises(AssertionError):
            change(pt.REPORTS + "link", "120000")


if __name__ == "__main__":
    unittest.main()
