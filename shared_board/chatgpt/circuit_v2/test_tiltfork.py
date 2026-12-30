"""Small independent cases for the conditional comparison."""
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiltfork as tf


class SectionTest(unittest.TestCase):
    def test_reversing_optimizations(self):
        w = tf.ADDED["R"]
        self.assertEqual(tf.envelope(tf.candidates(w))[:2],(100,100))
        forms = tuple(tf.poly(u) for u in tf.candidates(w))
        self.assertEqual(tf.at(forms,F(41,441)),F(4500,41))
        self.assertGreater(tf.at(forms,F(1,21)),F(4500,41))
        self.assertGreater(tf.at(forms,F(1)),F(4500,41))
        self.assertEqual(tf.feasible(forms,F(1,401),F(105))[0],0)

    def test_single_site(self):
        w=((2,3,8,9),)
        self.assertEqual(tf.envelope(tf.candidates(w))[:2],(F(22,5),)*2)
        for n in (3,4):
            row = tf.base(w)[:n]
            ordinary,scaled,total = tf.tree(w,row,F(1,100))
            self.assertEqual(total,n)
            self.assertEqual(ordinary,scaled)
            self.assertEqual(tf.at(scaled,F(1)),F(22,sum(w[0][:n])))

    def test_binary_discount(self):
        w=((1,1),(1,1))
        active=tf.base(w)[:3]
        plain,tight,n=tf.tree(w,active,F(1,20))
        self.assertEqual(n,3)
        self.assertEqual(tf.at(plain,F(1)),F(2))
        self.assertLess(tf.at(tight,F(1)),F(2))
        self.assertEqual(tf.feasible(tight,F(1,20),F(2))[0],1)

    def test_zero_clipping_and_inactive_first(self):
        w=((1,99),(1,1),(1,1))
        selected=tf.base(w)[:3]
        plain,tight,num=tf.tree(w,selected,F(1,1000))
        self.assertEqual(num,3)
        self.assertTrue(all(u[0]>=F(1,2) for u in tight))
        self.assertEqual(tf.at(plain,F(1)),200)
        self.assertLess(tf.at(tight,F(1)),200)

    def test_power_directly(self):
        u=(F(13,3),F(7,2),F(1,8))
        for z in (F(1,7), F(1,99), F(41,89),F(1)):
            self.assertEqual(tf.at((tf.poly(u),),z),prod(1+z*a for a in u)/z)
        self.assertEqual(tf.poly([F(0)]*4),(1,0,0,0,0))
        best=tf.feasible((tf.poly(u),),F(1,999),F(100))
        self.assertEqual(best[0],1)
        lo,hi=tf.factor(u)
        self.assertLessEqual(lo,best[1])
        self.assertLessEqual(best[1],hi+F(1,10**18))

    def test_all_downsets_of_four_bits(self):
        # These include families that no linear score separates. Only
        # the combinatorial bound on paths is being tested for them.
        families=[frozenset(),frozenset([()])]
        for _ in range(4):
            families=[frozenset([(0,)+v for v in b]+[(1,)+v for v in a])
                      for a in families for b in families if a<=b]
        self.assertEqual(len(set(families)),168)
        w=((1,12),(4,1),(3,11),(9,10))
        limit,upper,_=tf.envelope(tf.candidates(w))
        number=0
        edges=tf.base(w)
        for event in families:
            if len(event)<3:
                continue
            v0=1/(4*upper)
            alive=[(x,n) for x,n in edges if x in event]
            a,m,k=tf.tree(w,alive,v0)
            self.assertEqual((a,m,k),tf.tree(w,list(reversed(alive)),v0,True))
            self.assertEqual(tf.feasible(m,v0,limit)[0],1)
            number+=1
        self.assertEqual(number,162)

    def test_uniform_and_unequal(self):
        for w,value in [(((1,1),)*3,4),(((1,1),)*4,F(27,4)),(tf.WEIGHTS["C"],4)]:
            lo,hi,_=tf.envelope(tf.candidates(w))
            self.assertLessEqual(lo,value)
            self.assertGreaterEqual(hi,value)
            self.assertLess(hi-lo,F(1,10**14))

    def test_subtraction_uses_mass(self):
        # Integer site weights can be rescaled separately.
        a=tf.ADDED["V"]
        b=tuple(tuple(n*(13+i) for n in choices) for i,choices in enumerate(a))
        self.assertEqual(tf.candidates(a),tf.candidates(b))
        get=lambda w: tf.tree(w,[(x,n) for x,n in tf.base(w) if sum(x)<=2],F(1,10000))
        self.assertEqual(get(a),get(b))


if __name__=="__main__":
    unittest.main()
