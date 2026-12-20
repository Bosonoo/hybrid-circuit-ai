import unittest
from dovetailr_cases import audit,practice,COURSES,examples,choices,signature
from dovetailr_fit import LATCH
from dovetailr_scores import contrast


class TestDovetailR(unittest.TestCase):
    def test_audit(self):
        self.assertEqual(signature(audit()),LATCH)
        pauses,forms=choices()
        self.assertEqual(len(set(pauses)&set(forms)),48)
        self.assertEqual(len(examples("twice")),288)
    def test_order(self):
        a,b,c,d=map(practice,COURSES)
        self.assertEqual(sum(x["texts"]!=y["texts"] for x,y in zip(a,b)),576)
        self.assertEqual(sum(x["texts"]!=y["texts"] for x,y in zip(c,d)),576)
        for x,y in zip(a,b):
            self.assertEqual(sorted(x["texts"]),sorted(y["texts"]))
        self.assertEqual(sum(x["texts"][-1]!=y["texts"][-1] for x,y in zip(b,d)),576)
    def test_disjoint(self):
        a=examples("both")
        b=examples("twice")
        self.assertEqual([e["texts"] for e in a],[[e["texts"][0],e["texts"][-1]] for e in b])
        self.assertEqual([e["answer"] for e in a],[e["answer"] for e in b])
        self.assertTrue(all(len(r["texts"])==4 for r in b))
    def test_contrasts(self):
        x=dict(delay=22,both=26,ask=32,plain=40,unwanted=0,ready=0)
        d={k:dict(x) for k in COURSES}
        d["joint"].update(delay=30,both=30,ask=36,plain=38,ready=1)
        self.assertEqual(contrast(d)["passed"],1)
        d["joint"]["unwanted"]=1
        self.assertEqual(contrast(d)["passed"],0)
        d["joint"].update(unwanted=0,plain=37)
        self.assertEqual(contrast(d)["passed"],0)


if __name__=="__main__":
    unittest.main()
