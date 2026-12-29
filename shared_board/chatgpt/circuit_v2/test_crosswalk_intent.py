"""Test the common-state accounting and examiner bounds without generating a word."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crosswalk_intent import distinct,thresholds,mark


class Kept(unittest.TestCase):
    def test_join(self):
        from crosswalk_intent import aligned
        q=dict(seed=1,arm="a",n=4,j=32,form="seen",scene="near")
        r=dict(q,arm="b")
        events=[dict(q,prior=6),dict(r,prior=7)]
        self.assertEqual([x["prior"]for x in aligned(events,[r,q,r])],[7,6,7])
        self.assertNotIn("prior",q)
        with self.assertRaises(AssertionError):aligned(events+[events[1]],[q,r])
        with self.assertRaises(AssertionError):aligned(events,[r,dict(q,scene="far")])

    def test_open(self):
        rows=[dict(low=x,high=y)for x,y in [(0,1),(1,2),(2,2),(1,0)]]
        self.assertEqual(thresholds(rows),1)  # touching at a tie is insufficient
        self.assertEqual(thresholds(rows+[dict(low=-5,high=5)]),2)
        self.assertEqual(thresholds(rows[-2:]),0)

    def test_unique(self):
        x=dict(prior=1,original="abc",wording="hello",low=-2,high=1,arm="a",seed=1,safe=1)
        y=dict(x,prior=2)
        z=dict(x,prior=3,wording="other",safe=0)
        r,=distinct([x,y,z])
        self.assertEqual((r["states"],r["n"],r["safe"],r["pooled_best"],r["unique_best"]),(1,2,1,3,2))
        with self.assertRaises(AssertionError):distinct([x,dict(y,safe=0)])

    def test_permission(self):
        x=dict(role="story",selected=0,request="a",lead=45,spoken=0,base=1,raw=0,quiet=1)
        y=dict(x,role="withdraw",selected=1,request="b",lead=-30,spoken=1,raw=1,quiet=0)
        r=mark(x,y)
        self.assertEqual((r["ordered"],r["decided"],r["delivered"],r["missed_open"],r["broke_quiet"]),
                         (1,1,0,1,1))
        y.update(spoken=0)
        self.assertEqual(mark(x,y)["first_unsafe"],1)


if __name__=="__main__":unittest.main()
