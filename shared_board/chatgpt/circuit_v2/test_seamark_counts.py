"""Check the requested depth independently of the type that won."""
from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seamark_counts as test


class Tests(unittest.TestCase):
    def test_counterparts(self):
        pairs=test.key(1)
        self.assertEqual(len(pairs),48)
        for a,b in zip(pairs[::2],pairs[1::2]):
            self.assertEqual((a["length"],b["length"]),(1,len(a["words"])-1))
            self.assertEqual(a["words"],b["words"])
            self.assertNotEqual(a["statement"],b["statement"])

    def test_wrong_branch(self):
        # Correct first link, wrong last. Never compare depth with its own choice.
        v=dict(chain=7,count=4,first=4,depth=1,goal=3)
        self.assertEqual(test.check_chain(v,1),1)
        self.assertEqual(test.check_chain(v,4),0)
        with self.assertRaises(AssertionError):test.check_chain(dict(v,first=0),4)
        v=dict(v,first=1,chain=14)
        self.assertEqual(test.check_chain(v,4),1)

    def test_paired(self):
        cards={(j,s):1 for j in range(48) for s in test.SOURCES}
        self.assertEqual(test.book(cards)["complete"],24)
        same=dict(cards)
        same[0,"story"]=same[1,"story"]=same[3,"account"]=0
        self.assertEqual(test.book(same),dict(n=96,success=93,paired=46,complete=22))
        diff=test.transition(cards,same)
        self.assertEqual((diff["repaired"],diff["spoiled"]),(0,3))
        del same[0,"account"]
        with self.assertRaises(AssertionError):test.transition(cards,same)

    def test_flags(self):
        damage=dict(spoiled=8,repaired=2)
        hard=dict(repaired=10,spoiled=2)
        self.assertEqual(sum(test.flags(20,damage,hard,10).values()),3)
        self.assertEqual(sum(test.flags(20,hard,damage,9).values()),0)
        self.assertEqual(test.flags(0,damage,hard,0)["deposit"],0)


if __name__=="__main__":unittest.main()
