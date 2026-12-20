import unittest
from escrow_scores import decision
from escrow_run import select,reference
from escrow_cases import KEYS,DECKS


def mock():
    p={}
    for d in DECKS:
        for k in KEYS:
            a=dict(correct=14,opposite=0)
            b=dict(correct=18,opposite=1,lost=2,pairs=8)
            e={j:dict(both=9,lost=2,decisions=10) for j in ("clear","delayed","late")}
            p[d,k]=dict(native=(a,None),final=(b,e),early=(None,dict(late=dict(both=6))))
    return p,dict(final=dict(complete=36))


class TestScore(unittest.TestCase):
    def test_limits(self):
        a,b=mock()
        self.assertEqual(decision(a,b)["all_gates"],1)
        a["fresh","job"]["final"][1]["late"]["both"]-=1
        self.assertEqual(decision(a,b)["full"],0)
        self.assertEqual(decision(a,b)["narrow"],0)

    def test_interference(self):
        a,b=mock()
        a["original","object"]["final"][0]["lost"]+=1
        self.assertEqual(decision(a,b)["all_gates"],0)
        self.assertEqual(decision(a,b)["full"],1)

    def test_opposing(self):
        x=dict(yes=dict(early=[1.]*12,final=[2.]*12),no=dict(early=[1.]*12,final=[-1.]*12))
        self.assertEqual(select("reverse","yes",x),select("final","no",x))
        self.assertEqual(select("early","yes",x),select("early","no",x))
        self.assertEqual(select("final","no",x),[False]*12)
        self.assertEqual(select("native","no",x),[True]*12)

    def test_reference(self):
        with self.assertRaises(AssertionError):
            reference(dict(answers=dict(native=[True])),[False],2)
        with self.assertRaises(AssertionError):
            reference(dict(answers=dict(native=[True],final=[False])),[True],0)


if __name__=="__main__":
    unittest.main()
