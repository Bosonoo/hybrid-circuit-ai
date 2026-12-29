"""Check the public reconstruction, gains and independent safety vetoes."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fairway_counts as subject


class Verify(unittest.TestCase):
    def setUp(self):
        self.scores={}
        for name,exact,complete in zip(subject.ARMS,(30,33,36),(2,4,6),strict=True):
            for p in subject.PANELS:
                self.scores[name,p]=dict(true=exact,complete=complete,spoiled=1,
                            new_attempt=0,fresh_wrong=0,bad_extra=0)

    def test_rules(self):
        t=self.scores
        self.assertEqual(subject.gate(t)["passage"],1)
        for c,p,k,v in [("boost","novel","true",34),("group","novel","true",35),
                        ("group","novel","spoiled",2),("group","novel","complete",5),
                        ("group","late","complete",1),("group","known","new_attempt",1),
                        ("group","early","fresh_wrong",1),("group","known","bad_extra",1)]:
            alt=t.copy()
            alt[c,p]={**t[c,p],k:v}
            self.assertEqual(subject.gate(alt)["passage"],0)

    def test_identity(self):
        first=subject.public_reference(1)[-1]
        for (n,p,k),r in first.items():
            s=dict(r,cw_applied=r["route_drive"],cw_diff=-1,cw_attempt=-1,
                   cw_letters="abc",cw_proposed="def",cw_incoming="xyz",cw_baseline="same",
                   cw_entered=int(r["route_drive"]>0),cw_pressure=0)
            self.assertEqual(sum(v for t,v in subject.compare(s,s).items()if t!="eligible"),0)
            for f,bad in (("cw_incoming","Q"),("drives","x"),("cw_letters","123"),
                          ("cw_diff",0),("goal",9),("cw_attempt",0)):
                self.assertRaises(AssertionError,subject.compare,s,{**s,f:bad})


if __name__=="__main__":unittest.main()
