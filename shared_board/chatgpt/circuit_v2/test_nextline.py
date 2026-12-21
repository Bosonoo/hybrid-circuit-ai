"""NEXTLINE operational checks. No saved examples required."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from nextline import inspect,summarize

class Cases(unittest.TestCase):
    def setup_pair(self,other=None,good=1):
        start="Lou was a diver who came across a pocketbook on the way home."
        return inspect(start,other if other is not None else start,
             dict(job="diver",item="pocketbook"),"Lou",good)
    def test_copy(self):
        r=self.setup_pair()
        self.assertEqual([r[x] for x in ("same","word_copy","score","external","varied")],[1,1,1,0,0])
        self.assertEqual(self.setup_pair("Lou was a diver who found a pocketbook in the rain.")["varied"],0)
    def test_form(self):
        r=self.setup_pair("Lou wrapped the pocketbook in a cloth and hurried home.")
        self.assertEqual([r[x] for x in ("varied","rehearsed","external","external_fresh")],[1,1,1,0])
        self.assertEqual(self.setup_pair("Lou handed the pocketbook to a friend.")["external_fresh"],1)
        self.assertEqual(self.setup_pair("Lou wondered what was inside.")["mental"],1)
    def test_mismatch(self):
        self.assertEqual(self.setup_pair("Lou the mechanic wrapped the pocketbook.")["varied"],0)
        self.assertEqual(self.setup_pair("Lou the diver opened a bottle.")["varied"],0)
        self.assertEqual(self.setup_pair("Sue the diver opened the pocketbook.")["varied"],0)
        self.assertEqual(self.setup_pair("",0)["varied"],0)
    def test_totals(self):
        sample=[dict(study="inkwell",mode="sentence",actor="a",arm="own",seed=1,
                j=j//2,draw=j%2,**self.setup_pair("Lou handed the pocketbook to a friend."))
                for j in range(12)]
        self.assertEqual(summarize(sample)[0]["signal"],1)
        with self.assertRaises(AssertionError):
            summarize(sample[1:]+[sample[-1]])

if __name__=="__main__":
    unittest.main()
