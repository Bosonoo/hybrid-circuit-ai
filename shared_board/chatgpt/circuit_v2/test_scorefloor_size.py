"""Independent synthetic proposals at the full problem size and aggregate tests."""
from pathlib import Path
from random import Random
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorefloor as r
import scorefloor_verify as v
from scorefloor_math import Floor, GRID, compute
from test_scorefield import problem

class Full(unittest.TestCase):
    def test_orthogonal_split(self):
        # 22 constraints on 32 coordinates. Seven coordinates remain free.
        # A coordinate matrix in the last 22 dimensions guarantees rank.
        rng = Random(67225)
        b = [[rng.randrange(-9, 10) for _ in range(3)]+[0]*7+
             [int(i == j) for j in range(22)] for i in range(22)]
        h = [rng.randrange(2, 9) for i in range(22)]
        n = sum(z*z for z in h)+1
        test = [Floor(problem(b), n, x) for x in ([min(h)]*22, h)]
        for _ in range(60):
            x = tuple(rng.randrange(-100,101) for _ in range(3))
            weak, full = [p.node(x) for p in test]
            v.certify(test[0], x, weak)
            v.certify(test[1], x, full)
            self.assertLessEqual(full.floor, weak.floor)
            self.assertLessEqual(full.top, weak.top)
        for p in test:
            record = compute(p, cap=32)
            v.audit(Floor(problem(b), n, p.margin), record)
            ray = p.node((1,2,3))
            with self.assertRaises(AssertionError):
                v.certify(p, (1,3,2), ray)
            with self.assertRaises(AssertionError):
                v.certify(p, ray.v, ray._replace(floor=ray.floor+1000, top=ray.top+1000))

    def test_output(self):
        first = dict(upper=GRID, lower=0)
        second = dict(upper=GRID//2, lower=0)
        w, p = r.cut([first, second], dict(D="3/4", L="1/3"), dict(tau_lo="1/8", tau_hi="1/7"))
        self.assertEqual((w["tau_lo"], w["tau_hi"], p["tau_lo"]), ("1/8","1/2","1/3"))
        self.assertEqual(p["share_lo"], "4/9")
        with self.assertRaises(AssertionError):
            r.cut([dict(lower=GRID//2, upper=GRID), dict(lower=0, upper=GRID//4)],
                  dict(D="3/4", L="1/3"), dict(tau_lo="1/8", tau_hi="1/7"))
        d = dict(table="193051", seed="1", arm="vary", panel="onward", j="11", mode="profile", missing=0)
        record = r.summary([dict(**d, **p)], (193051,1,"vary","onward"), "profile")
        self.assertEqual((record["n"], record["share_open2"]), (1,1))
        self.assertEqual(record["tau_le2"], 1)
        self.assertEqual(record["tau_gt10"], 1)
        self.assertEqual(r.summary([], (193051,1,"vary","onward"), "weakest")["tau_med_lo"], "NA")


if __name__ == "__main__":
    unittest.main()
