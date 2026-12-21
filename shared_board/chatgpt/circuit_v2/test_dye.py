"""Test copying versus using a page, independent of the trained actor."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dye_scores import effect,describe,g


def word(x):
    return dict(text=x,reason="end")


def fake(direct,own,twin):
    return dict(direct=word(direct),empty=word(direct),own=word(own),twin=word(twin),chosen=word(own))


class TestDye(unittest.TestCase):
    def test_spoiled(self):
        a=effect(0,1,1,1,fake("bakery","Red.","blue"))
        self.assertEqual([a[x] for x in ("old_spoil","present_spoil","swap_old","eligible","strict")],[1,0,1,1,0])
        self.assertEqual(describe([a]*9,{})["copy_test"],0)
        self.assertEqual(describe([a]*10,{})["copy_test"],1)
        self.assertEqual(describe([a]*6,{})["swap_test"],1)

    def test_transfer(self):
        for s,r in g.HISTORIES:
            for d in (0,1):
                a=effect(d,1-d,s,r,fake("lost",g.PLACES[s^d^r],g.PLACES[s^d^r^1]))
                self.assertEqual([a[x] for x in ("repair","old","all_move","strict")],[1,0,0,1])
        bad=effect(-1,1,0,0,fake("bakery","red","blue"))
        self.assertEqual((bad["valid"],bad["direct"],bad["old"],bad["strict"]),(0,0,0,0))

    def test_independent_other(self):
        a=effect(0,0,0,0,fake("bakery","hall","hall"))
        self.assertEqual((a["spoil"],a["other_spoil"],a["eligible"]),(1,1,0))
        mixed=fake("bakery","red","blue")
        mixed["empty"]=word("hall")
        with self.assertRaises(AssertionError):
            effect(0,1,0,0,mixed)


if __name__=="__main__":
    unittest.main()
