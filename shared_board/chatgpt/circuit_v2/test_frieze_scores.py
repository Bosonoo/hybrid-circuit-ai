import unittest
from frieze_scores import decision


class PanelCheck(unittest.TestCase):
    def deck(self,k,stuck=0):
        return (dict(seed=1,all1=k,all2=k,stuck=stuck,at_end=0,extra=0,timeout=0,cancel=48,replayed=48),
                [dict(travel2=1) for _ in range(48)],[list(range(6)) for _ in range(48)])

    def test_all(self):
        a=decision(self.deck(44),self.deck(0),self.deck(20))
        self.assertEqual(a["passed"],1)
        self.assertFalse(a["close"])

    def test_low_effect(self):
        self.assertFalse(decision(self.deck(44),self.deck(0),self.deck(21))["passed"])

    def test_no_stuck(self):
        self.assertFalse(decision(self.deck(48),self.deck(0,1),self.deck(0))["passed"])

    def test_coupling(self):
        m=self.deck(0)
        m[1][39]["travel2"]=0
        self.assertFalse(decision(self.deck(48),self.deck(0),m)["passed"])
