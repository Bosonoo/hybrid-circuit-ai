import unittest
from restate_scores import shifts


class Shifts(unittest.TestCase):
    def test_cancellation_cannot_hide_a_new_loss(self):
        first=[dict(ok=k) for k in (1,1,0)]
        second=[dict(ok=k) for k in (0,1,1)]
        self.assertEqual(shifts(first,second,"ok"),(1,1))
        with self.assertRaises(AssertionError):
            shifts(first,second[:2],"ok")
