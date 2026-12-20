"""Keep language labels paired and out of the menu."""
import unittest
from doorwayr_train import BLIND,COURSE,fit
from doorway_train import fit as previous
from doorwayr_cases import practice,deck,audit,blind


class Shift(unittest.TestCase):
    def test_same_fit(self):
        self.assertIs(previous,fit)
        a=audit()
        self.assertEqual(a["course"],COURSE)
        self.assertEqual(a["blind"],BLIND)
        self.assertEqual(a["letters"][:2],[55888,66968])

    def test_same_practice_slots(self):
        for p,q in zip(deck(False),practice(),strict=True):
            self.assertEqual((p["group"],p["intent"]),(q["group"],q["intent"]))
            self.assertEqual(p["prompt"]==q["prompt"],p["group"]%16<8)

    def test_triplets(self):
        q=list(blind())
        self.assertEqual([u["intent"] for u in q],[0,1,2]*96)
        self.assertEqual([u["group"] for u in q],[n//3 for n in range(288)])
        self.assertTrue(all(set(u)=={"intent","prompt","group"} for u in q))
