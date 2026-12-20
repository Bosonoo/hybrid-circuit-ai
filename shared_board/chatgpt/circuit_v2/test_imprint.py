import unittest
import numpy as np
import imprint as p


class MatchTest(unittest.TestCase):
    def test_continuations_cannot_cross_questions_or_end(self):
        a=np.array([1,9,3,2,8+32768+4096,16+32768+16384,3+32768,2,27+32768],np.uint16)
        self.assertEqual(list(p.intervals(a)),[[0,8],[19]])

    def test_spans_merge_and_preserve_positions(self):
        a=[0,8,0,10]+[0]*9
        self.assertEqual(p.recover(p.positions(a),len(a)),a)
        self.assertEqual(p.matches(a)["match8"],12)
        self.assertEqual(p.matches(a)["match12"],0)
        with self.assertRaises(AssertionError):
            p.recover([[1,9]],9)

    def test_false_hit_near_end(self):
        e=p.SCENES[4]
        a=p.context("Renli had a mirror. "+("x "*1800)+"Mirror spoke.",e)
        self.assertEqual(a["object_caps"],1)
        self.assertEqual(a["late_lower"],0)
        self.assertEqual(a["last_both"],0)
        self.assertEqual(a["near_late"],0)
        self.assertEqual(p.context("x "*900+"Renli "+("x "*49)+"mirror",e)["near_late"],1)
        self.assertEqual(p.context("x "*900+"Renli "+("x "*50)+"mirror",e)["near_late"],0)

    def test_twins_and_wait(self):
        x=p.twins("the big RED hen.","the big red hen!")
        self.assertEqual(x["equal_words"],1)
        self.assertEqual(x["equal_text"],0)
        self.assertEqual(x["twin8"],0)
        self.assertEqual(p.twins("a b c","a b")["prefix"],2)
        self.assertTrue(p.practical("I'll wait.",True))
        self.assertTrue(p.practical(" Wait ",True))
        self.assertFalse(p.practical("wait",False))
        self.assertFalse(p.practical("I won't wait.",True))


if __name__=="__main__":
    unittest.main()
