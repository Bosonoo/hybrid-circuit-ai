"""Isolate repeated work within a single source inventory."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_inventory as inv


class Scans(unittest.TestCase):
    def setUp(self):
        self.calls = 0
        self.state = "first"

        def leaf():
            self.calls += 1
            return {"value": self.state}

        self.leaf = leaf
        self.module = SimpleNamespace(code=leaf)
        self.scan = SimpleNamespace(code=lambda: [self.module.code() for _ in range(3)])

    def test_one_scan(self):
        first = self.scan.code()
        self.assertEqual(inv.grouped(self.scan.code, [self.module]), first)
        self.assertEqual(self.calls, 4)
        self.state = "second"
        self.assertNotEqual(inv.grouped(self.scan.code, [self.module]), first)
        self.assertEqual(self.calls, 5)
        self.assertIs(self.module.code, self.leaf)

    def test_undo(self):
        with self.assertRaises(LookupError):
            inv.grouped(lambda: self.module.code()["lost"], [self.module])
        self.assertIs(self.module.code, self.leaf)
        with patch.object(inv, "active_count", return_value=2):
            with self.assertRaises(RuntimeError):
                inv.grouped(self.scan.code, [self.module])

    def test_change(self):
        before = self.scan.code
        for during in (True, False):
            def altered():
                self.state = "second"
                if during:
                    self.scan.code()
            self.state = "first"
            with self.assertRaisesRegex(RuntimeError, "during" if during else "before final"):
                with redirect_stdout(StringIO()):
                    inv.exercise(self.scan, [self.module], altered)
            self.assertIs(self.scan.code, before)
            self.assertIs(self.module.code, self.leaf)


if __name__ == "__main__":
    unittest.main()
