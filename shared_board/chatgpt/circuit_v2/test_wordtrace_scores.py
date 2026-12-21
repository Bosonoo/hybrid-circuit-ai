"""WORDTRACE. A measurement of repairs must also count damage."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wordtrace_scores import summarize,calculate,VIEWS


def one(ok,keep=True):
    details=dict(installed=1,remained=1,available=int(keep),dominates=0,clear=0,turns=3,
             chosen_turn=1,chosen_slot=2,tie=0,border=0,error=0.)
    observed=dict(right=int(ok),ended=1,confidence=.7,turn=0 if ok else 1,position=2)
    return dict(details=details,policy=.85,arms={v:dict(observed,
                right=int(not ok) if v=="early" else int(ok)) for v in VIEWS})


class Accounting(unittest.TestCase):
    def test_repairs(self):
        rows=[one(True),one(False),one(False,False)]
        z=summarize(rows,"early")
        assert z["fixed"]==2 and z["spoiled"]==1 and z["net"]==1
        assert z["lost"]==1 and z["retained_miss"]==1 and z["spoke_later"]==2
        totals=calculate(rows*24)
        assert totals["early"]==24 and not totals["predict_rows"]
        assert totals["protect"] and not totals["question"] and not totals["predict_small"]

    def test_zero(self):
        rows=[one(True)]*72
        v=calculate(rows)
        assert v["early"]==-72 and not v["predict_rows"]
        assert v["predict_small"] and not v["protect"]


if __name__=="__main__":
    unittest.main()
