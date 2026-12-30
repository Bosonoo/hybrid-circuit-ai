"""Unit checks for the affine endpoint and the first two implementation errors."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import planewire as p
import planewire_check as checks


class Plane(unittest.TestCase):
    def test_release(self):
        # The earlier holder participates and must release.
        z=p.simulate((15,6,8),(1,1,1))[-1]
        self.assertLess(z[0],0)
        self.assertGreater(z[2],0)

    def test_unique_receiver(self):
        # A singleton receiver cannot be its own rival.
        z=p.simulate((9,14,2,4),(1,1,1))[-1]
        self.assertGreater(z[1],0)
        self.assertLess(z[0],0)

    def test_rows(self):
        rows=list(checks.certify())
        self.assertEqual(set(q["setting"]for q in rows),set(range(9)))
        self.assertTrue(any(q["tight"]for q in rows))

    def test_ray(self):
        for k in range(1,5):
            s=checks.obstruction(k)
            self.assertEqual(s["distinct"],(4**k-2**k)//2)
            self.assertEqual(s["copies"],2**k)

    def test_growing_population(self):
        for n in (1,80,10**45):
            for polarity in (-1,1):
                z=p.simulate((1,14,6,8),(polarity,)*3,n)[-1]
                self.assertGreaterEqual(z[0],F(1,32*(n+4)**2))
                self.assertTrue(all(q<0 for q in z[1:]))

    def test_noise(self):
        with self.assertRaises(AssertionError):
            p.simulate((15,14),(F(11,10),1,0))


if __name__=="__main__":
    unittest.main()
