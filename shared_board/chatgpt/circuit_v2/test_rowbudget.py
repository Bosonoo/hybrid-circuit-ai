"""Exact examples and rejection checks on ROWBUDGET's public proof tables."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import rowbudget_proof as rp


class ArithmeticProof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.deck = rp.records("sourcehull_inputs")
        cls.dual = rp.records("rowbudget_duals")
        cls.limits = rp.records("rowbudget_impossible")

    def test_public(self):
        self.assertEqual(rp.check(),(814,6,1474,1667))

    def test_break_construction(self):
        candidate = rp.records("rowbudget_counts")[51]
        old,new = rp.words(self.deck[51])
        rp.certify(candidate,old,new)
        candidate["old_left"]="0"
        with self.assertRaises(AssertionError):
            rp.certify(candidate,old,new)

    def test_bad_weights(self):
        old,new = rp.words(self.deck[0])
        original = [r for r in self.dual if rp.index(r)==0]
        for name,value in (("lower","7"),("equal","-1"),("weights","w0.0.0")):
            with self.subTest(name=name):
                wrong = deepcopy(original)
                wrong[0][name]=value
                with self.assertRaises(AssertionError):
                    rp.cannot_use_two(old,new,wrong)

    def test_missing_branch(self):
        old,new = rp.words(self.deck[14])
        work = [r for r in self.dual if rp.index(r)==14 and r["job"]!="limit"]
        with self.assertRaises(AssertionError):
            rp.cannot_use_two(old,new,work)

    def test_excess_mass(self):
        old,new = rp.words(self.deck[34])
        work = deepcopy([r for r in self.limits if rp.index(r)==34])
        for r in work:
            r["coefficient"]="4"
        with self.assertRaises(AssertionError):
            rp.impossible(old,new,work)


    def test_two_columns(self):
        # Account 17. Same words as the limiting construction, margin 1/4.
        old,new = rp.words(self.deck[51])
        a,b = "hdhhba","kakcfe"
        c = rp.records("rowbudget_counts")[51]
        self.assertEqual([old[int(c[k])] for k in ("old_left","old_right")],[a,b])
        self.assertEqual([int(c[k]) for k in ("site_k","rival_k","site_l","rival_l")],[4,1,3,2])
        def safe(x,y):
            return all(v!=w or v=="a" for v,w in zip(x,y,strict=True))
        self.assertTrue(safe(a,b))
        for v,covered in [(a,[3,7,8]),(b,[1,2,4,5,6,7,9])]:
            self.assertEqual([i for i,t in enumerate(new,1) if safe(t,v)],covered)

    def test_midpoint_example(self):
        old,new = rp.words(self.deck[3])
        self.assertEqual(old,"aaaaa bbbba bijda ichha jhiia kibjb kijba ljkja milcd".split())
        def coordinates(w):
            return [int(w[j]=="a")-int(w[j]==v) for j,v in [(3,"b"),(3,"c"),(0,"b"),(1,"i")]]
        for u in old:
            i,j,s,t = coordinates(u)
            self.assertGreaterEqual(i+j,s+t)
        self.assertEqual(new[:2],["bbbba","bcbcb"])
        self.assertEqual([coordinates(u)[:3] for u in new[:2]],[[-1,0,-1],[0,-1,-1]])

    def test_one_harm(self):
        old,new = rp.words(self.deck[35])
        self.assertEqual(new[4],"eaeeba")
        cols,harms = rp.arrays(old,new)
        active = [i for i,x in enumerate(zip(*harms)) if max(x)==1]
        self.assertEqual(len(active),30)
        def adv(v,j,b):
            return int(v[j]=="a")-int(v[j]==b)
        for i in active:
            self.assertTrue(any(all(adv(v,j,b)<=c[i] for v,c in zip(old,cols,strict=True))
                                for j,b in ((0,"e"),(2,"e"),(4,"b"))))

    def test_seven(self):
        # Direct check of the printed lower certificate for account 17.
        old,new = rp.words(self.deck[51])
        self.assertEqual(old,"aaaaaa bbbbba edacga efakba gbbjaa ghfgca hdhhba iciiba jfjfea kakcfe".split())
        self.assertEqual(new,"adcddb bbbbba bcbcca ccbbba dedbba efeeba fgbfcc gfgcdd ghfgba".split())
        weights = dict([((0,"e"),1),((0,"g"),1),((1,"b"),1),((1,"c"),1),((1,"d"),3)])
        lift = ("2012210200/1 2020110220/1 1001101000/1 2011201010/2 2011201010/2 "
                "2010201210/1 2111111000/2 4131301420/1 3130200330/1").split()
        keys = [(j,chr(97+i)) for j in range(6) for i in range(1,27)]
        def col(w,k):
            j,s = k
            return int(w[j]=="a")-int(w[j]==s)
        def cost(v):
            return sum(v[k]*z for k,z in weights.items())
        self.assertEqual(sum(weights.values()),7)
        self.assertTrue(all(any(col(w,k)==-1 for w in new) for k in weights))
        self.assertEqual(max(cost({k:-col(w,k) for k in keys}) for w in new),1)
        for w,s in zip(new,lift,strict=True):
            digits,t = s.split("/")
            a = [F(int(i),int(t)) for i in digits]
            self.assertEqual(len(a),len(old))
            self.assertLessEqual(sum(a),19)
            v = {k:sum(x*col(vv,k) for x,vv in zip(a,old)) for k in keys}
            self.assertTrue(all(v[k]>=-col(w,k) for k in keys))
            self.assertEqual(cost(v),1)
        # The weak row bounds every multiplier's mass by 7/rho.
        # The supplied multiplier / rho attains this mass on H and
        # attains 1/rho for one incoming atom, meeting both bounds.
        for L, ratio in ((32,F(1419,203)),(2048,F(90795,12971))):
            rho = F(1,19*L)
            self.assertEqual((1+7/rho)/(1+1/rho),ratio)


if __name__=="__main__":
    unittest.main()
