"""SPURWIRE controls. Requires only standard-library Python."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import markwire_cases as mc
import spurwire as p
import spurwire_check as check


class TestSpur(unittest.TestCase):
    def test_orbits(self):
        self.assertEqual([len(check.canonical(t)) for t in range(1, 6)], [2, 9, 66, 712, 10457])
        self.assertEqual(len(p.catalogue()), 65)
        collision = [v for v in p.catalogue().values() if len(v) > 1]
        self.assertEqual(collision, [(((1, 2, 4, 7, 8), 8), ((3, 5, 6, 8), 8))])

    def test_coincident_limiting_sends(self):
        # Two sites with the same public record and label can have different
        # private prefixes. Nominal end and tag signals never condition a
        # full-scale change on earlier outcomes.
        at_zero = {p.terminal(ab, F(0)) for ab, _ in p.catalogue()}
        self.assertEqual(len(at_zero), 1)
        self.assertEqual(p.tag(False, F(0)), p.tag(True, F(0)))
        self.assertEqual(p.relay((1,1,2), F(0)), p.relay((0,0,2), F(0)))
        self.assertEqual(p.label(1 | (1 << 3)), p.label(0))
        self.assertEqual(p.label(1 | (1 << 5)), 8)

    def test_certificate(self):
        early, tags = check.certificate(False)
        self.assertEqual(sum(x["relay"] for x in early), 100)
        self.assertEqual(sum(x["final"] for x in early), 150)
        self.assertEqual(sum(x["contrasts"] for x in tags), 1393)
        self.assertEqual((early, tags), check.certificate(True))

    def test_need_tilt(self):
        # The contacts (0,1), (2,3), (2,4) leave label 1 at the holder.
        # Its nominal point is only one away from the zero-contact label.
        end = p.terminal((1,0,0), F(0))
        i, j = 1, 0
        self.assertEqual(max(abs(a[0]-b[0]) for a,b in zip(end[i],end[j])), 1)
        book = p.terminal((1,0,0), F(1,6))
        self.assertGreater(max(abs(a[0]-b[0]) for a,b in zip(book[i],book[j])), 1)

    def test_every_endpoint(self):
        w, _ = mc.build(6, 0, [(1, 2), (1, 3), (0, 1), (1, 4)])
        for err in product((-1, 1), repeat=8):
            noise = tuple(zip(err[::2], err[1::2]))
            for v in (0, 1):
                out = p.simulate(w, 2, v, noise)
                for got, want in zip(out, mc.forward(w, 4)[1:], strict=True):
                    for a, b in zip(got, want, strict=True):
                        self.assertGreaterEqual((2*b-1)*a, F(1, 216))

    def test_decisions_in_both_directions(self):
        for v in (0, 1):
            for m in (2, 3, 6, 11):
                for j, w in enumerate(mc.paired(m+2)):
                    self.assertGreater(check.trial(w, m, v, j+1, 10**36)[0], 0)

    def test_noise_rejected(self):
        w = mc.paired(4)[0]
        with self.assertRaises(AssertionError):
            p.simulate(w, 2, 1, [(0,0)]*3 + [(0,F(101,100))])
        with self.assertRaises(AssertionError):
            p.simulate(w, 2, 0, [(0,0)]*4, slack=-1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    unittest.main()
