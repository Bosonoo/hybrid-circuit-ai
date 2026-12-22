from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from endpaper_cool import pause,decide


class Guard(unittest.TestCase):
    def test_tighter(self):
        self.assertTrue(pause(76,False))
        self.assertTrue(pause(75,True))
        self.assertTrue(pause(74,True))
        self.assertFalse(pause(73,True))
        self.assertFalse(pause(75,False))

    def test_stops(self):
        good=dict(celsius=70,disk=17000,ac=True,free_mib=7800)
        with self.assertRaises(RuntimeError):
            decide(dict(good,celsius=82),False,False)
        with self.assertRaises(RuntimeError):
            decide(dict(good,disk=12287),False,False)
        self.assertEqual(decide(dict(good,ac=False),False,False),"power")
        self.assertEqual(decide(dict(good,free_mib=4000),False,True),"busy")


if __name__=="__main__":
    unittest.main()
