import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plot_scores import positions,band,common
from vellum_cases import TOPICS


class StoryTests(unittest.TestCase):
    def test_boundaries(self):
        msg="word "*899+"Risby's compass. "+"word "*298+"HARBOUR compass."
        n,h=positions(msg,TOPICS[0])
        self.assertEqual(n,1201)
        self.assertEqual(h["name"],[900])
        self.assertEqual(h["item"],[901,1201])
        seq=list(band("fixture",1,0,"long",n,h,True))
        self.assertEqual(sum(d["words"] for d in seq),1201)
        self.assertEqual([d["name"] for d in seq],[0,0,0,1,0,0])
        self.assertEqual([d["item"] for d in seq],[0,0,0,0,1,1])
        self.assertFalse(any(d["both"] for d in seq))

    def test_censoring(self):
        size,h=positions("Risby and the compasses",TOPICS[0])
        seq=list(band("fixture",1,0,"short",size,h,False))
        self.assertEqual([d["reached"] for d in seq],[True]+[False]*5)
        self.assertFalse(any(d["item"] for d in seq))

    def test_prefix(self):
        self.assertEqual(common([],[]),0)
        self.assertEqual(common([9,10],[9,10]),2)
        self.assertEqual(common([9,10],[9]),1)
        self.assertEqual(common([9,10,11],[9,20,11]),1)


if __name__=="__main__":
    unittest.main()
