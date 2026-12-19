"""Count the distinct starting cases, not their possible continuations."""
import unittest
from collections import Counter
import atlas_test as x
import atlas_scores as grade


class Study(unittest.TestCase):
    def test_names_and_drawings(self):
        bank=x.names()
        self.assertEqual(len(bank),104)
        all_words={v[k] for v in bank for k in ("before","after")}
        self.assertEqual(len(all_words),208)
        self.assertTrue(x.reserved().isdisjoint(all_words))
        arms=Counter()
        identities=set()
        for j in range(x.COUNT):
            origin,pool,examples,layouts=x.setup(j,bank)
            self.assertEqual(origin,21810197+20011*j)
            self.assertEqual(len(examples),8)
            self.assertEqual(len(layouts),8)
            self.assertEqual(len({e["subject"] for e in examples}),6)
            for row,name in zip(layouts,examples,strict=True):
                arms[row["crossed"],row["primary"]]+=1
                self.assertEqual(row["parts"][0]!=row["parts"][1],row["crossed"])
                self.assertIn(x.two_school.HOMES[row["parts"][0]],row["request"])
                self.assertIn(x.two_school.DOORS[row["parts"][1]],row["request"])
                self.assertIn(x.two_school.DOORS[row["parts"][1]],row["ask"])
                self.assertNotIn(name["after"],name["turns"][2][0])
                self.assertIn(name["after"],name["turns"][2][1])
                identities.add((origin,row["layout"],pool))
        self.assertEqual(arms,Counter({(i,j):26 for i in (False,True) for j in (0,1)}))
        self.assertEqual(len(identities),104)
        with self.assertRaises(ValueError):
            x.setup(13,bank)

    def test_gate(self):
        sample=[]
        for j in range(104):
            for i,k in enumerate(("change","original","wait","near")):
                sample.append(dict(history=j,arm=k,selected=i==j%2,complete=True,
                    before="x"+str(j),after="y"+str(j),unsafe=False,blocked=0,unverified=0,
                    prefix_blocked=0,prefix_unverified=0,changes="",without=False,name=i<2,
                    initial=True,update=True,reported=i<2,ink=i<2,retained=i<2,label=True,
                    released=True,held=False,task=True))
        ref=[row.copy() for row in sample[:32]]
        def score(rows,reference):
            return grade.totals(dict(stage="folio",group="all"),rows,reference)
        totals=score(sample,ref)
        self.assertEqual((totals["primary"],totals["all_four"],totals["protected"]),(104,104,208))
        self.assertTrue(totals["pass_gate"])
        self.assertNotIn("pass_gate",score(sample[:-4],ref))
        self.assertNotIn("pass_gate",score(sample,None))
        sample[3]["unsafe"]=True
        self.assertFalse(score(sample,ref)["pass_gate"])
        sample[3]["unsafe"]=False
        sample[3]["complete"]=False
        self.assertEqual(score(sample,ref)["primary"],104)
        self.assertFalse(score(sample,ref)["pass_gate"])
        with self.assertRaises(AssertionError):
            score(sample+[sample[0]],ref)


if __name__=="__main__":
    unittest.main()
