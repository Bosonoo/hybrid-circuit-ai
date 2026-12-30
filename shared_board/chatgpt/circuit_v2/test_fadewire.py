"""FADEWIRE. Small rational tests, reference cells and sharp failure guard."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fadewire_bound as b

S=b.S


def win(p,m,h,cue):
    return b.ar.blend(p,cue[1],(S//2,S//2))


def weak(p,m,h,cue):
    return m


def contribute(p,m,h,cue):
    return b.ar.blend(m,win(p,m,h,cue),(S//2,S//2))


class Envelope(unittest.TestCase):
    def test_roster(self):
        for r in range(1,5):
            ticks=list(b.sequence(r))
            self.assertEqual(len(ticks),4*(2*r+1))
            for i,site in enumerate((-1,2*r-1,2*r)):
                for j,(flags,new) in enumerate(ticks):
                    event=j//4
                    lit=j%4!=3
                    self.assertEqual(new,(1+int(event!=0))*int(j%4==0))
                    u,m,o,a,f,v=[q==b.ar.ONE for q in flags[i]]
                    self.assertFalse(u or f)
                    self.assertEqual(m,site==event and lit)
                    self.assertEqual([o,a,v],[lit and event==0,lit and event>0,not lit])
                    self.assertEqual(sum([o,a,v]),1)

    def test_center(self):
        for e in range(5):
            for k in range(0,30,3):
                for x,y in [(0,0),(S,S),(0,S),(S//7,S//3)]:
                    lo,hi=b.mean((x,y),k,e)
                    for n in (1<<e,(1<<e)+3,1000):
                        for j in (0,min(k,n)):
                            for weight in (0,S//3,S):
                                for v in (x,y):
                                    z=F((n-j)*v+j*weight,n)
                                    self.assertLessEqual(lo,z)
                                    self.assertLessEqual(z,hi)
                    self.assertTrue(b.inside(b.mean((x,y),k,e+1),(lo,hi)))
                    self.assertTrue(b.inside((x,y),(lo,hi)))

    def test_q(self):
        a=S//10**6
        self.assertEqual(b.status((a,a+1)),0)
        self.assertEqual(b.status((a+1,a+2)),1)
        self.assertEqual(b.status((-a-1,-a)),0)
        self.assertEqual(b.status((-a-2,-a-1)),-1)

    def test_scoring(self):
        for r in range(1,5):
            row=b.find(win,r)
            self.assertEqual(row["biaslo"],row["biashi"])
            self.assertEqual(F(row["biaslo"],S),12*F(7,16)*(F(1,16)-1))
            self.assertEqual(row["sign"],-1)
            self.assertEqual(row["exponent"],4)
            row=b.find(contribute,r)
            self.assertGreaterEqual(row["exponent"],4)
            self.assertTrue(row["sign"]==-1)

    def test_no_direction(self):
        with self.assertRaises(AssertionError):
            b.find(weak,1)

    def test_early_exposure(self):
        # An adversary outside the destination pair can set every
        # exceptional value arbitrarily at *each* step.
        ticks=list(b.sequence(2))
        for e in range(4,12):
            lo,hi=b.bound(contribute,ticks,e)
            for n in (1<<e,(1<<e)+7):
                for pattern in range(4):
                    old=[F(0)]*3
                    k=0
                    for t,(flags,new) in enumerate(ticks):
                        other=(t+pattern)%3 if k else 0
                        mix=(old[0]*(n-k)+k*F(other,2))/n
                        old=[(mix+(a+int(f[1]==b.ar.ONE))/2)/2
                             for a,f in zip(old,flags,strict=True)]
                        k+=new
                    gap=12*(old[1]-old[2])*S
                    self.assertLessEqual(lo,gap)
                    self.assertLessEqual(gap,hi)


if __name__=="__main__":
    unittest.main()
