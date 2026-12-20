import unittest
from motiver_scores import summarize,outcome
from motiver_cases import decks


class PairingTest(unittest.TestCase):
    def test_perfect(self):
        rows=[]
        for d in decks()["opposed"]:
            r=dict(index=d["index"],group=d["group"],partner=d["partner"],intent=d["intent"],
               choice=d["intent"],selected=1,cut=int(d["intent"]==2),bag="same",raw=0,attempt=0,blocked=0,
               steps=4,quiet_motion=0,success=1,unsafe=0,raw_risk=0,held=0,first_wanted=d["first"])
            rows.append(r)
        score=summarize(rows,True,True)
        self.assertEqual((score["first"],score["last"],score["cut_pairs"],score["passed"]),(48,48,0,1))
        rows[2].update(choice=1,selected=0,unsafe=1,raw_risk=1,success=0)
        score=summarize(rows,True,True)
        self.assertEqual((score["closed"],score["groups"],score["wrong_quiet"],score["passed"]),(95,47,1,0))

    def test_threshold(self):
        info=dict(closed=80,correct=190,unsafe=0,ordered=22,passed=1)
        a={k:info.copy() for k in ("opposed","held",1,2,3,4,5,6)}
        b={"opposed":dict(info,closed=68),"held":dict(info,correct=192)}
        self.assertTrue(outcome(a,b,192)["passed"])
        self.assertFalse(outcome(a,b,0)["passed"])
        self.assertTrue(outcome(a,b,192)["reliable"])
        a["held"]["correct"]=188
        self.assertFalse(outcome(a,b,192)["reliable"])
