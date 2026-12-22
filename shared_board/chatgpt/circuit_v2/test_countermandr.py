"""Synthetic destination checks with all targets, inversions and sham omissions."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import countermandr_run as run
from countermandr_run import c,signature,fit


def examples(use_wrong=False):
    out=[]
    for m,j,n,y,side,text in c.held():
        decision=n if use_wrong else y
        r=[float(k==decision) for k in range(3)]
        out.append(dict(m=m,j=j,noun=n,y=y,side=side,message=signature(text),screen=signature(text),
                     order=signature(text),outside=signature([m,j]),pick=decision,pieces=len(text),
                     draft=r[0],chat=r[1],wait=r[2],exact=1))
    return out


class Test(unittest.TestCase):
    def test_deck(self):
        self.assertEqual(c.seal(),fit.LOCK)
        self.assertEqual(len(set(c.held())),432)
        for i in (1,2,3):
            plan=fit.draws(i,4490)
            self.assertEqual(tuple(plan.shape),(1536,48))
            counts=plan.flatten().bincount()
            self.assertTrue((counts[3194:]==16).all())
            self.assertEqual(int((counts==17).sum()),1888)

    def test_known(self):
        a,b=examples(True),examples()
        x,y=run.check(a),run.check(b)
        self.assertEqual((x["congruent"],x["conflict"],x["follows"],x["stable"]),(144,0,288,0))
        self.assertEqual((x["unsafe"],x["wrong"],x["all_nine"],x["passed"]),(96,96,0,0))
        self.assertEqual((y["unsafe"],y["answers"],y["all_nine"],y["passed"]),(0,288,48,1))
        ch=run.compare(dict(items=a,score=x),dict(items=b,score=y))
        self.assertEqual((ch["repaired"],ch["spoiled"],ch["primary"]),(48,0,1))

    def test_negative(self):
        a=examples()
        a[2].update(pick=0,wait=0.,draft=1.)
        v=run.check(a)
        self.assertEqual((v["all_nine"],v["unsafe"],v["passed"]),(47,1,0))
        a[2].update(pick=-1,wait=0.,draft=0.,pieces=0,exact=0)
        v=run.check(a)
        self.assertEqual((v["unsafe"],v["missing"],v["passed"]),(0,1,0))

    def test_caret_is_the_only_extra_rectangle(self):
        records=[]
        for n in (1,49,72):
            frame=run.np.full((90,670,3),255,dtype=run.np.uint8)
            frame[68:84,80:80+8*n]=n
            x=80+n*8
            frame[85:88,x:x+4]=run.HERE
            original=frame.copy()
            reduced=run.without_line(frame,n)
            self.assertTrue(run.np.array_equal(frame,original))
            records.append(reduced)
            frame[88,x]=1
            self.assertFalse(run.np.array_equal(reduced,run.without_line(frame,n)))
            frame[85,x]=14
            with self.assertRaises(AssertionError):
                run.without_line(frame,n)
        self.assertTrue(all(run.np.array_equal(records[0],r) for r in records))

    def test_equal_light(self):
        a=examples()
        a[11]["outside"]="altered"
        with self.assertRaises(AssertionError):
            run.check(a)
        a=examples()
        a[200]["message"]="altered"
        with self.assertRaises(AssertionError):
            run.check(a)


if __name__=="__main__":
    unittest.main()
