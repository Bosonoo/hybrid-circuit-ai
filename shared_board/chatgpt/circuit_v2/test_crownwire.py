"""Check the six-level endpoint and the temporary alphabet at the change of code."""
from fractions import Fraction as F
from itertools import combinations_with_replacement
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import crownwire as c
import markwire_cases as scenes


class Crown(unittest.TestCase):
    def test_sums(self):
        seen=set()
        for a,b in combinations_with_replacement((0,1,2),2):
            s=c.TAGS[a]+c.TAGS[b]
            self.assertNotIn(s,seen)
            self.assertNotIn(c.unused(s),(a+3,b+3))
            seen.add(s)
        self.assertEqual(len(seen),6)
        with self.assertRaises(AssertionError):c.unused(1)

    def test_augmented_alphabet(self):
        for k,m in ((5,2),(7,3),(10,4),(18,7)):
            book,index=c.letters(k,m)
            self.assertEqual(len(set(book)),(1<<(k-m))+1)
            for w,v in enumerate(book):
                self.assertEqual(index[v],w)
                for j,d in enumerate(v):
                    if d!=1:self.assertEqual(d,2*((w>>j)&1))

    def test_spacing(self):
        for t in (F(1,12),F(1,500),F(1,10**40)):
            for gap in (3,4,5):
                z=[c.place(v,gap,t)for v in range(6)if v!=gap]
                self.assertTrue(0<=min(z)and max(z)<=5)
                self.assertTrue(all(b-a>=1+t for a,b in zip(z,z[1:])))
                self.assertTrue(z[2]<F(5,2)<z[3])

    def test_special_then_literal(self):
        self.assertEqual(c.protected(1+16,3,4),(8,1))
        self.assertEqual(c.protected(1+8,3,4),(0,0))
        self.assertEqual(c.protected(1+2+8+16,3,4),(4,1))

    def test_first_contact(self):
        for at in range(7):
            w=scenes.build(4,0,[(0,3) if i==at else (1,3)for i in range(6)])[0]
            for idle in (0,1):
                ans=c.simulate(w,5,2,idle,lambda i,j:F(-2,3),10**27,regime="beyond")
                for z,s in zip(ans,scenes.forward(w,6)[1:],strict=True):
                    self.assertEqual(tuple(int(q>0)for q in z),s+(0,))

    def test_opposing_signs(self):
        for v in range(16):
            w=scenes.build(3,2,[(2,1),(1,0),(2,1),(0,2),(2,1),(1,0)])[0]
            for idle in range(2):
                ans=c.simulate(w,5,2,idle,lambda i,h:1-2*((v>>((i%2)*2+h))&1),K=4)
                z=list(ans)[-1]
                self.assertEqual(tuple(int(q>0)for q in z),scenes.forward(w,6)[-1])


if __name__=="__main__":
    unittest.main()
