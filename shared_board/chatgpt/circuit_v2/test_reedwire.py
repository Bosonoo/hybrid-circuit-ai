"""Checks for one-scalar rectified exchange with exact rational arithmetic."""
import itertools
from fractions import Fraction as F
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import reedwire as a


class Reed(unittest.TestCase):
    def test_gates(self):
        for sign in range(-31,32):
            v=F(sign,31)
            for b in (0,1):
                self.assertEqual(a.select(b,v),v*b)
            for z in (0,F(1,5),F(1,2)):
                self.assertEqual(a.bounded(v,z),max(0,min(v,z)))

    def test_gaps(self):
        # Include the infinite tail bound even at a finite horizon.
        for n,d,tail in itertools.product((2,33,2**71-1),range(5),(0,F(1,2),F(4,7))):
            x=F(1,n)
            self.assertEqual(list(a.digits(x*(d+tail)/8,x,1)),[(d-2)*x])
        for length in (1,3,16,128):
            self.assertEqual(list(a.digits(0,0,length)),length*[0])
            a.shortcut(F(1,19),tuple(4 if j%3 else 0 for j in range(length)))

    def test_prefix_signs(self):
        for bits in itertools.product((0,1),repeat=8):
            old=bits[:1]
            for t,u in enumerate(bits[1:],1):
                check=tuple(bits[j]*(-1)**sum(bits[j+1:t]) for j in range(t))
                self.assertEqual(old,check)
                y,old=a.transmitter(old,u)
                self.assertEqual(y,u*sum(F(1+x,8**(j+1)) for j,x in enumerate(check)))
                self.assertTrue(0<=y<=F(2,7))

    def test_three_sites(self):
        edges=list(itertools.combinations(range(3),2))
        for seed in range(3):
            for steps in itertools.product(edges,repeat=3):
                moves=[tuple(int(i==seed) for i in range(3))]
                moves.extend(tuple(int(i in edge) for i in range(3)) for edge in steps)
                expected=list(moves[0])
                rows=list(a.play(iter(moves)))
                self.assertEqual(len(rows),4)
                for t,(i,j) in enumerate(steps,1):
                    expected[i],expected[j]=expected[j],expected[i]
                    self.assertEqual(tuple(F(c,3) for c in expected),rows[t])

    def test_constant_pair(self):
        for n in (2,7):
            for start in (0,1,n-1):
                signals=[tuple(int(j==start) for j in range(n))]
                signals+=32*[tuple(int(j<2) for j in range(n))]
                states=list(a.play(iter(signals)))
                for k,v in enumerate(states):
                    who=start^(k%2) if start<2 else start
                    self.assertEqual(v[who],F(1,n))
                    self.assertEqual(v.count(0),n-1)

    def test_opaque_prefixes(self):
        # A consumed tick must use no future input.
        source=random.Random(7719)
        for n in (3,7,23):
            bits=[0]*n
            bits[source.randrange(n)]=1
            pending=tuple(bits)
            asked=0
            def channel():
                nonlocal asked
                while True:
                    asked+=1
                    yield pending
            proc=a.play(channel())
            self.assertEqual(next(proc),tuple(F(i,n) for i in bits))
            for t in range(21):
                i,j=source.sample(range(n),2)
                pending=tuple(int(l in (i,j)) for l in range(n))
                bits[i],bits[j]=bits[j],bits[i]
                result=next(proc)
                self.assertEqual(asked,t+2)
                self.assertEqual(result,tuple(F(z,n) for z in bits))


if __name__=="__main__":
    unittest.main()
