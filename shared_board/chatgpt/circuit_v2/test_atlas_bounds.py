import unittest
from atlas_bounds import interval


class Cases(unittest.TestCase):
    def test_short(self):
        d=interval({0:dict(primary=6,complete=13,negative=14)},{1:7})
        self.assertEqual((d["graded"],d["failed_at_gate"],d["pending"]),(8,1,88))
        self.assertEqual((d["primary"],d["primary_ceiling"],d["negative_ceiling"]),(6,101,204))
        self.assertTrue(d["excluded_by_count"])
        self.assertFalse(d["all_panels"])

    def test_all(self):
        d=interval({k:dict(primary=8,complete=16,negative=16) for k in range(12)},{12:4})
        self.assertTrue(d["all_panels"])
        self.assertFalse(d["all_visits"])
        self.assertEqual((d["primary"],d["primary_ceiling"]),(96,100))

    def test_no_duplicate(self):
        with self.assertRaises(AssertionError):
            interval({1:dict(primary=0,complete=0,negative=0)},{1:2})
        with self.assertRaises(AssertionError):
            interval({},{13:1})
        with self.assertRaises(AssertionError):
            interval({},{1:9})
