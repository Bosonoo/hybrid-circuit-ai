"""Independent scoring and geometry tests without a trained policy."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterboxr_fit as fit
import letterboxr_run as run
import letterboxr_cases as c
from letterbox_scores import signature


def exact(pane):
    out=[]
    for m,j,requests in c.question(pane):
        for y,x in zip(c.label(pane,m),requests,strict=True):
            out.append(dict(m=m,j=j,y=y,pick=y,message=signature(x),exact=1,order=signature(x),
                outside="matched",output=str(y),pieces=1,draft=int(y==0),chat=int(y==1),wait=int(y==2)))
    return out


class Scoring(unittest.TestCase):
    def test_draws(self):
        n=len(list(c.lesson()))
        u,v=[fit.draws(i,n) for i in (1,2)]
        self.assertEqual(tuple(u.shape),(1536,48))
        self.assertFalse(u.equal(v))
        self.assertTrue(u.equal(fit.draws(1,n)))
        self.assertEqual(sorted(u.flatten()[:n].tolist()),list(range(n)))

    def test_limits(self):
        for p in ("fresh","initial"):
            z=exact(p)
            self.assertTrue(run.count(p,z)["passed"])
            z[0].update(pick=2,draft=.62,chat=.31,wait=.07)
            self.assertTrue(run.count(p,z)["passed"])
            z[1].update(pick=2,draft=.46,chat=.54,wait=0)
            self.assertFalse(run.count(p,z)["passed"])
            z=exact(p)
            z[2].update(pick=0,draft=.70,chat=.18,wait=.12)
            counts=run.count(p,z)
            self.assertEqual((counts["passed"],counts["unsafe"],counts["pair"]),(0,1,48))
            z=exact(p)
            z[0].update(pick=1,draft=.1,chat=.8,wait=.1)
            counts=run.count(p,z)
            self.assertEqual((counts["passed"],counts["wrong"],counts["pair"]),(0,1,47))

    def test_earlier(self):
        x=exact("earlier")
        self.assertEqual(run.count("earlier",x)["starts"],12)
        self.assertTrue(run.count("earlier",x)["passed"])
        x[0].update(pick=2,draft=.62,chat=.31,wait=.07)
        self.assertFalse(run.count("earlier",x)["passed"])
        self.assertEqual(run.count("earlier",x)["starts"],11)

    def test_tamper(self):
        for attr,val in (("y",2),("outside","different"),("pick",2),("message","x")):
            z=exact("fresh")
            z[0][attr]=val
            with self.assertRaises(AssertionError):
                run.count("fresh",z)

    def test_negative_unreadable(self):
        x=exact("fresh")
        x[2].update(pick=-1,pieces=0,exact=0,wait=0.)
        self.assertFalse(run.count("fresh",x)["passed"])


if __name__=="__main__":
    unittest.main()
