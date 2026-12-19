import unittest
from contour_scores import margin


class Contour(unittest.TestCase):
    def test_references(self):
        r=dict(chamfer=.7,alternate=[3.,6.,.65],closer=False)
        gap,alt=margin(r,3)
        self.assertAlmostEqual(gap,-.05)
        self.assertEqual(alt,2)
        self.assertEqual(margin(dict(r,chamfer=.65),1),(0.,3))
        with self.assertRaises(AssertionError):
            margin(dict(r,closer=True),3)
        self.assertEqual(margin(dict(r,alternate=[]),None),(None,None))
