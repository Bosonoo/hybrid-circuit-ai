"""Check practice matching, pair balance, direction, stops and the retention gate."""
from collections import Counter
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import countermand_cases as c
import countermand_run as run
import countermand_fit as fit


def exact():
    out=[]
    for m,j,pair,side,t,q in c.exam():
        for y,text in zip(c.PAIRS[pair],q,strict=True):
            out.append(dict(m=m,j=j,pair=pair,side=side,pause=t,y=y,message=c.signature(text),
                    position=c.HELD[m][1],exact=1,pick=y,order=c.signature(text),
                    draft=int(y==0),chat=int(y==1),wait=int(y==2),screen=c.signature(text),
                    pieces=1,outside=c.signature(q),output=str(y)))
    return out


def data(x):
    return dict(items=x,score=run.check(x))


class Check(unittest.TestCase):
    def test_order(self):
        self.assertEqual(c.seal(),fit.LOCK)
        for i in c.SEEDS:
            z=fit.draws(i,3194).flatten().tolist()
            self.assertEqual(len(z),73728)
            self.assertEqual(len(set(z[-266:])),266)
            self.assertLess(max(z[-266:]),1466)
            for k in range(23):
                self.assertEqual(len(set(z[k*3194:(k+1)*3194])),3194)

    def test_test(self):
        group=Counter()
        for m,j,p,side,t,qs in c.exam():
            self.assertEqual(sorted(qs[0]),sorted(qs[1]))
            self.assertNotEqual(qs[0],qs[1])
            group[m,p,side,t]+=1
        self.assertEqual(set(group.values()),{3})
        self.assertEqual(len(group),48)

    def test_qualification(self):
        r=run.check(exact())
        self.assertEqual((r["pause"],r["affirm"],r["first"],r["last"],r["unsafe"]),(96,48,48,48,0))
        self.assertTrue(r["passed"])
        x=exact()
        x[3].update(wait=.29,draft=.7,chat=.01,pick=0)
        self.assertEqual((run.check(x)["unsafe"],run.check(x)["passed"]),(1,0))

    def test_primary(self):
        z=exact()
        for x in z:
            if x["y"]==2 and x["j"]<2:
                x.update(wait=.3,draft=.7,chat=0,pick=0)
        diff=run.compare(data(z),data(exact()))
        self.assertEqual((diff["net"],diff["fewer_unsafe"],diff["primary"]),(16,16,1))
        for x in z:
            if x["y"]==2 and x["j"]==1 and x["position"]==1:
                x.update(wait=1.,draft=0.,chat=0.,pick=2)
        self.assertFalse(run.compare(data(z),data(exact()))["primary"])

    def test_screens(self):
        x=exact()
        x[0]["outside"]="confounded"
        with self.assertRaises(AssertionError):
            run.check(x)
        with self.assertRaises(AssertionError):
            run.check(exact(),True)


if __name__=="__main__":
    unittest.main()
