"""Finite ALLRIVAL controls, including the discarded unmarked allocation."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import allrival as ar
from allrival_study import cases


class TestMark(unittest.TestCase):
    def test_initial_failure(self):
        i,L,words = next(z for z in cases() if z[0]==5)
        marks = ar.pack(words)
        self.assertEqual((L,len(words),marks),(5,2,((0,5),(1,5))))
        t = F(1,2)
        bad = []
        for w in words:
            masses = []
            for j,a in enumerate(w):
                other = 1 if a!=1 else 2
                r = dict(marks).get(j,other)
                masses.append({other if r==a else r:1-t})
            bad.append(ar.column(t,masses,26))
        self.assertTrue(all(c[3*26]==0 for c in bad))
        self.assertIsNone(ar.measured(bad,ar.harms(words,26)))
        good = ar.disjoint(words,26,marks,t,32)
        self.assertTrue(all(c[3*26]==t for c in good))
        self.assertEqual(ar.certify(words,26,good,t,F(1,4)),F(2,15))

    def test_single(self):
        for k in range(2,9):
            word = ((1,)*k,)
            for mu in (F(1,16),F(1,2),F(3,4),F(1)):
                t,u = ar.high(1,mu)
                cols = ar.disjoint(word,2,ar.pack(word),t,3)
                self.assertEqual(ar.certify(word,2,cols,t,u),0)
                self.assertEqual(ar.measured(((t,)*k,),ar.harms(word,1)),(t,t,t))

    def test_high(self):
        for L in range(2,10):
            for s in range(2,L+1):
                W = tuple(tuple(1 if i==j else 2 for j in range(L)) for i in range(s))
                marks = tuple((j,1) for j in range(s))
                self.assertEqual(len(ar.pack(W)),s)
                for mu in (F(1,24),F(1,5),F(3,4),F(1)):
                    t,u = ar.high(s,mu)
                    self.assertTrue(u>=mu)
                    cols = ar.disjoint(W,2,marks,t,s)
                    self.assertEqual(ar.certify(W,2,cols,t,u),ar.score(t,u))

    def test_constrained(self):
        for s in (2,3):
            profile = (2,1) if s==2 else (2,2)
            for i in range(12,19):
                t = F(i,36)
                for mu in (F(1,16),F(1,6),F(1,4),t):
                    w,p,u = ar.special(profile,t,mu,sum(profile))
                    self.assertEqual(u, max(mu,t*t if s==2 else t-F(1,4)))
                    ar.certify(w,3,p,t,u)
        with self.assertRaises(AssertionError):
            ar.special((2,1),F(1,3),F(1,10),2)

    def test_thirds(self):
        for L in range(2,7):
            for count in range(L+1,2*L+1):
                profile = (2,)*(count-L)+(1,)*(2*L-count)
                for mu in (F(1,80),F(1,6),F(1,3)):
                    t = F(1,3)
                    w,p,u = ar.special(profile,t,mu,count)
                    self.assertEqual(u,max(mu,t/count))
                    ar.certify(w,3,p,t,u)

    def test_three_sites(self):
        for j in range(25,31):
            t = F(j,75)
            w,p,u = ar.special((2,2,2),t,F(1,24),6)
            self.assertEqual(u,(7*t-2)/6)
            ar.certify(w,3,p,t,u)

    def test_read_and_projection(self):
        for j in range(20,31):
            t = F(j,60)
            _,rows,u = ar.special((2,1),t,F(1,16),3)
            hit = tuple(tuple(c[i] for i in (0,1,3)) for c in rows)
            v = (3*t-1)/2
            self.assertEqual(hit,((t,0,0),(0,t,0),(v,v,t)))
            read = ((1-t)/2,(1-t)/2,t)
            projection = (t,t,1-2*t)
            dot = lambda a,b:sum(r*s for r,s in zip(a,b))
            self.assertEqual(u,t*t)
            self.assertTrue(all(dot(read,col)==u for col in zip(*hit)))
            self.assertTrue(all(dot(projection,row)==u for row in hit))
            self.assertTrue(all(dot(read,col)>=u for col in zip(*rows)))
            if t>F(1,3):
                self.assertLess(dot(projection,list(zip(*hit))[-1]),u)
            if t==F(2,5):
                self.assertEqual(dot(projection,list(zip(*hit))[-1]),F(2,25))
                self.assertEqual(u,F(4,25))

    def test_invalid(self):
        for w in ((),((0,1),),((1,1),(1,1)),((1,1),(1,))):
            with self.assertRaises(AssertionError):
                ar.pack(w)
        with self.assertRaises(AssertionError):
            ar.disjoint(((1,1),(2,2)),2,((0,1),(1,1)),F(1,2),2)
        with self.assertRaises(AssertionError):
            ar.column(F(1,2),[{1:F(3,8),2:F(1,4)}],2)

    def test_one_position(self):
        from gapcurve_exact import make
        for k in range(1,6):
            h = [tuple(int(j==i) for j in range(k)) for i in range(k)]
            old = set(range(k))
            for s in range(1,min(3,k)+1):
                t = F(1,s)
                p = make(s,old,old,k,F(1,12),t)
                self.assertEqual(ar.measured(p,h),(t*t,t*t,t))


if __name__=="__main__":
    unittest.main()
