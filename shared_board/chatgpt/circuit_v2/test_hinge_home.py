"""Boundary checks for the local training runner. No GPU work."""
import unittest
from hinge_home import decide


class LocalRunner(unittest.TestCase):
    def sample(self,c,ac=True,free=7000,disk=16384):
        return dict(celsius=c,ac=ac,free_mib=free,disk=disk)

    def test_do_not_start_on_battery(self):
        self.assertEqual(decide(self.sample(60,False),False,True),"power")
        self.assertEqual(decide(self.sample(70,False),False,False),"power")

    def test_device_admission(self):
        self.assertEqual(decide(self.sample(65,free=6655),False,True),"busy")
        self.assertEqual(decide(self.sample(65,free=6656),False,True),"run")
        self.assertEqual(decide(self.sample(65,free=3300),False,False),"run")

    def test_hysteresis(self):
        self.assertEqual(decide(self.sample(78),False,False),"run")
        self.assertEqual(decide(self.sample(79),False,False),"cool")
        self.assertEqual(decide(self.sample(75),True,False),"cool")
        self.assertEqual(decide(self.sample(74),True,False),"run")

    def test_hard_limits(self):
        for q in (self.sample(82),self.sample(68,disk=12287)):
            with self.assertRaises(RuntimeError):
                decide(q,False,False)
