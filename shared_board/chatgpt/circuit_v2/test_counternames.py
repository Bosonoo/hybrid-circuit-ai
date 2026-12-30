"""Boundary checks on COUNTERNAMES. Only invented integer outcomes."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import counternames_grade as c


def trial():
    return dict(pair=0, side=0, role=0, panel="gap5", initial_l=1001, initial_h=1004,
                post_l=-1010, post_h=-1005, final_l=-1050, final_h=-1010, correct=0,
                early=0, confident=1, site_l=-200, site_h=-196,
                receipt="a"*64, fixed="1/4", adapt="13/50", universal="1/5")


class Timing(unittest.TestCase):
    def test_flags(self):
        z = trial()
        c.verify(z)
        for field in (dict(early=1), dict(correct=1), dict(initial_l=1000), dict(adapt="6/25")):
            with self.assertRaises(AssertionError):
                c.verify({**z, **field})

    def test_threshold(self):
        z = trial()
        rows = [z, {**z, "adapt":"2599999/10000000"}, {**z,"side":1,"role":1}]
        stats = c.report(rows,"all",0,"additional")
        self.assertEqual((stats["strict"], stats["material"], stats["names"]), (3, 2, 1))
        self.assertEqual(stats["max_gain"], "1/100")
        self.assertEqual((stats["lost"], stats["site_excluded"], stats["site_rescue"]), (3,0,0))

    def test_limits(self):
        line = dict(panel="additional", n=1000, material=29, mode="both")
        fits = [dict(line, seed=j) for j in range(6)]
        main = dict(mode="all",panel="additional", trials=6912, n=6000, material=59, lost=160,
                    site_excluded=152, errors=100, excluded_errors=65)
        ask = dict(mode="all",panel="reword",trials=1728,errors=100,accessible_errors=65)
        # The checks isolate each boundary. These are independent dummy counts.
        lines = [*fits, main, ask]
        d = c.verdict(lines)
        self.assertEqual((d["primary"], d["positions"], d["available"], d["blocked"]), (1,1,1,1))
        fits[0]["material"] = 30
        self.assertEqual(c.verdict(lines)["primary"], 0)
        fits[0]["material"] = 29
        main["material"] = 60
        main["site_excluded"] = 151
        self.assertEqual(c.verdict(lines)["primary"], 0)
        self.assertEqual(c.verdict(lines)["positions"], 0)
        ask["errors"] = main["errors"] = 49
        self.assertEqual(c.verdict(lines)["available"], 0)
        self.assertEqual(c.verdict(lines)["blocked"], 0)

    def test_separate_groups(self):
        x = dict(trial(), mode="local", seed=1, final_l=1200, final_h=1250, correct=1)
        rows = [dict(x, panel=g, side=a, role=b) for g in ("gap4","gap5")
                for a in (0,1) for b in range(3)]
        self.assertEqual(c.report(rows, "local", 1, "additional")["six"], 2)
        rows[5]["confident"] = 0
        self.assertEqual(c.report(rows, "local", 1, "additional")["six"], 1)
        rows[6]["correct"] = 0
        self.assertEqual(c.report(rows, "local", 1, "additional")["six"], 0)


if __name__ == "__main__":
    unittest.main()
