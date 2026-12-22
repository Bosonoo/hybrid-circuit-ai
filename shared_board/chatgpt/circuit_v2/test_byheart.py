import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import byheart_cell as c
import byheart_measure as m
import numpy as np


class Check(unittest.TestCase):
    def test_split_and_restart(self):
        u,v=c.tables()
        a=m.emitted(u,[[43,23],[44,39]])
        b=m.emitted(u,[[43,23,44,39]])
        self.assertTrue(np.array_equal(a,b))
        h=m.emitted(u,[[43,23]])
        z=np.frombuffer(h.astype("<f8").tobytes(),dtype="<f8")
        self.assertTrue(np.array_equal(c.update(u,c.update(u,z,44),39),a))
        self.assertEqual(c.current(u,z,3),0.)
        self.assertEqual(c.current(u,np.zeros(c.WIDTH),43),0.)
        self.assertTrue(np.array_equal(u[:8],v[:8]))

    def test_one_piece(self):
        u,v=c.tables()
        s=m.emitted(u,[[756]])
        self.assertAlmostEqual(c.current(u,s,756),1.)
        self.assertNotEqual(c.current(u,s,756),c.current(v,s,756))
        with self.assertRaises(AssertionError):
            c.update(u,s,1)

    def test_no_future(self):
        self.assertEqual(m.first({"ids":[41,4,33]}),m.first({"ids":[41]}))
        self.assertEqual(m.first({"ids":[],"reason":"end"}),3)
        with self.assertRaises(AssertionError):
            m.first({"ids":[],"reason":"limit"})

    def test_sham(self):
        rng=np.random.default_rng(776)
        x=rng.normal(size=(25,7))
        f=rng.normal(size=25)
        args=x,f,np.roll(f,3),f.copy()
        p=c.features("aligned",*args)
        z=c.features("swapped",*args)
        self.assertEqual(p.shape,(25,15))
        w=c.fit(p,np.sign(f))
        self.assertTrue(np.array_equal(c.predict(p,w),c.predict(z,w)))
        self.assertFalse(np.array_equal(p,c.features("mismatch",*args)))
        self.assertEqual(len(c.fit(x,np.zeros(25))),8)
        self.assertTrue((c.predict(x,c.fit(x,np.zeros(25)))<0.).all())

    def test_no_cross_question(self):
        rows=[dict(panel="begin",event="later",sim=x,peak=.50,direct=int(x>=0),evidence=int(x<0))
              for x in (-.5,.1,.7)]
        r=m.compare(rows+[dict(rows[0],panel="word"),dict(rows[0],event="change")])
        self.assertEqual((r["n"],r["match"],r["peak"],r["passed"]),(2,1.,.5,0))
        self.assertEqual(m.compare(rows[:1])["match"],None)


if __name__=="__main__":
    unittest.main()
