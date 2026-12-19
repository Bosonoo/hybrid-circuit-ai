import unittest
import band_scores as s


class Register(unittest.TestCase):
    def test_exact(self):
        d=dict(prior=20,swatch=100,exchange=100,erase_loss=20,continuous=540,near=960,lift=60,replay=True)
        self.assertTrue(s.qualify(d))
        for k in d:
            self.assertFalse(s.qualify({**d,k:d[k]-1}))
        self.assertEqual([s.gap(t) for t in (-.06,-.05,.05,.06)],["darker","about","about","lighter"])
