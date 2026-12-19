import unittest
from random import Random

from book_ballad import frame,request,thread
from book_salon import accept,options
from vellum_cases import TOPICS,tests,excluded,stamp
from vellum_scores import assess,SIGNATURE
from overlap_grade import lineage


class Trials(unittest.TestCase):
    def test_fixed(self):
        self.assertEqual(stamp(),SIGNATURE)
        terms,forms=excluded()
        self.assertEqual(len(terms),12)
        self.assertEqual(len(forms),60)
        self.assertEqual(len(set(s for row in tests() for s in row)),60)

    def test_novel(self):
        # No need to create or access any private training documents here.
        allowed=accept()
        for visit in tests():
            for q in visit:
                self.assertFalse(allowed([("user",q),("assistant","No.")]))
        r=Random(4197)
        self.assertGreater(sum(allowed(options(r)) for _ in range(100)),50)

    def test_threads(self):
        r=Random(78115)
        fragments=("A page with an apple.","John has an apple.","An apple fell down.")
        kinds=set()
        for _ in range(32):
            m=thread(r,"apple",fragments)
            if m is None:
                continue
            story=frame(r,"apple",fragments,m)
            self.assertTrue(all(story.count(t)==1 for t in fragments))
            self.assertTrue(story.startswith(m["head"]) and story.endswith(m["end"]))
            q,_=request(r,m)
            self.assertTrue(m["a"] in q or "apple" in q or m["role"] in q)
            kinds.add(m["kind"])
        self.assertEqual(len(kinds),3)

    def test_history(self):
        c=dict(weave=True,cast=True,ballad=True,parts="3,2,3")
        self.assertEqual(lineage(c),{"salon","ballads","castclean"})
        with self.assertRaises(AssertionError):
            lineage(dict(c,parts="2,1,3"))

    def test_measure(self):
        x=TOPICS[0]
        r=assess("What happened to Risby?","end",x)
        self.assertTrue(r["question"])
        self.assertFalse(assess("What happened?","end",x)["question"])
        self.assertFalse(assess("What? Risby?","end",x)["question"])
        self.assertFalse(assess("A map, a map, a map.","end",x)["list3"])
        self.assertTrue(assess("1. A box\n2. A cup\n3. A mat","end",x)["list3"])
        s=assess("Risby the apprentice left the harbour to seek a missing compass.","limit",x)
        self.assertTrue(s["first"] and s["job"] and s["place"] and s["item"] and s["late_item"])
        self.assertFalse(s["ended"] or s["late"])


if __name__=="__main__":
    unittest.main()
