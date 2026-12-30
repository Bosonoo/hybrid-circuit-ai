"""Checks against finite dynamic programming and direct quadrature."""
from fractions import Fraction as F
from itertools import islice
from math import exp,comb
from pathlib import Path
import sys
import unittest
import csv

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pivotgain as p
import pivotgain_finite as f
import secondwire_opt as s


def quadrature(x,n):
    """Use midpoint rectangles for a diagnostic, outside the proof.

    Advance the moment integrals with the binomial theorem.
    """
    if x==0:return 0,0
    h=x/n
    area=value=0.
    g=[[0.]*(i+1)for i in range(8)]
    for t in range(n):
        u=(t+.5)*h
        z=exp(u)-1.25-.75*u
        y=(exp(u)-2)/4-min(z,0)
        for i,row in enumerate(g):
            if z<=i:continue
            for j in range(i,0,-1):
                row[j]=sum(row[k]*comb(j,k)*h**(j-k)for k in range(j+1))
            v=h*min(1,z-i)
            row[0]+=v
            if i==0:
                y-=row[-1]-v/2
            else:
                d=1
                for j in range(2,i+1):d*=j
                y-=row[-1]/d
        area+=h*max(0,-y)
        value+=h*(x-u)*max(0,-y)
    return area,value


class Gain(unittest.TestCase):
    def test_triangles(self):
        for b in (4,5,14,31):
            for i,x in enumerate(islice(f.convolution(b),2*b)):
                self.assertEqual(s.delta(i,F(1,b)),F(4*x,b**i))

    def test_finite(self):
        src=Path(__file__).resolve().parent/"metrics"/"pairwire_second_online_001.csv"
        paths={}
        for r in csv.DictReader(src.read_text(encoding="ascii").splitlines()):
            q=F(r["q"])
            t=int(r["t"])
            if not(F(0)<q<=F(1,4)and q.numerator==1):continue
            b=q.denominator
            if b not in paths:
                paths[b]={}
                f.gain(b,paths[b])
            if t not in paths[b] and t>1:
                self.assertLess(max(paths[b]),t)
                d=[s.delta(i,q)for i in range(t-1)]
                x=s.correction(t,q,d)
            else:x=paths[b].get(t,F())
            self.assertEqual(F(r["saved"]),x)
        self.assertGreaterEqual(len(paths),2)

    def test_tie(self):
        path={}
        x=f.gain(4,path)
        self.assertEqual((6,7,1),(x["left"],x["right"],x["ties"]))
        self.assertEqual(path[6],path[7])
        self.assertLess(path[5],path[6])
        self.assertLess(path[8],path[7])

    def test_disjoint(self):
        path={}
        x=f.gain(20,path)
        self.assertEqual((14,25,40,33),(x["end"],x["second"],x["stop"],x["left"]))
        self.assertEqual(max(path.values()),path[33])

    def test_brackets(self):
        rows,stats=p.peak()
        self.assertEqual(17,len(rows))
        self.assertEqual([224429574940,12838173655,7640566791,9580050383],
                         [r["low"]for r in stats])
        self.assertTrue(all(r["high"]==r["low"]+1 for r in stats))

    def test_primitive(self):
        for x in (F(2,5),F(1),F(3,2),F(17,8),F(224429575,10**8),F(12,5)):
            a,b=quadrature(float(x),8192)
            for j,goal in enumerate((a,b),1):
                l,r=p.mass(x,j,False),p.mass(x,j,True)
                self.assertLess(l,r)
                self.assertLess(r-l,F(1,10**14))
                self.assertLess(abs(float(r)-goal),1e-7)

    def test_tail(self):
        x=p.v.BOUND
        lo,hi=p.direction(x,x)
        self.assertLess(hi,0)
        self.assertLess(p.falling(F(224,100),F(225,100)),0)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    unittest.main()
