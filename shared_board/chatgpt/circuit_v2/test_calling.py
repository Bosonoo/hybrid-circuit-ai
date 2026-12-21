"""Free-response audit controls, including a repeated word and missing first name."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import calling_scores as c


def response(*words,person="Ann",line="Ann the weaver saw a spoon."):
    z={k:dict(text=x or "",reason="end" if x is not None else "limit") for k,x in zip(c.KEYS,words,strict=True)}
    return c.view(z,(person,"spoon","weaver"),line)


class Test(unittest.TestCase):
    def test_swap(self):
        r=response("weaver"," Ann ","spoon")
        self.assertEqual((r["score"],r["available"],r["possible"],r["triplet"]),(0,3,1,0))
        self.assertEqual(r["first"],1)
        self.assertEqual((r["name_to_job"],r["job_to_object"]),(1,1))

    def test_repeat(self):
        r=response("Ann","spoon","Ann")
        self.assertEqual((r["score"],r["available"],r["repeats_name"],r["recoverable"]),(2,2,1,0))
        z=c.totals([r,response("Ann","Ann","Ann")])
        self.assertEqual((z["n"],z["all_same"],z["job_as_name"]),(2,1,2))

    def test_cases(self):
        r=response("ann","spoon.",None)
        self.assertEqual((r["given_name"],r["given_object"],r["given_job"],r["available"]),(4,4,5,0))
        d=response("Ann","spoon","weaver",person="")
        self.assertEqual((d["available"],d["score"],d["first"],d["accepted"]),(2,2,0,0))
        empty=c.totals([])
        self.assertEqual(empty["available"],0)

    def test_equal_pair(self):
        r=dict(**response("Ann","spoon","Ann"),different=0)
        self.assertEqual(c.compare(r,r)["job_tracks_name"],0)
        d=dict(r,different=1)
        g=dict(**response("Bo","spoon","Bo",person="Bo",line="Bo held a spoon."),different=1)
        self.assertEqual(c.compare(d,g)["job_tracks_name"],1)
        self.assertEqual(c.compare(d,g)["both_first"],0)


if __name__=="__main__":
    unittest.main()
