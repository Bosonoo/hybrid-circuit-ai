"""FIXWIRE. Mathematical controls for the finite optimization."""
import unittest
import sys
from math import comb, perm
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fixwire as c
import fixwire_orders as opt
import fixwire_audit as direct
import fixwire_rates as rates


class Counts(unittest.TestCase):
    def test_weights(self):
        for n in range(2,17):
            for t in (1,2,3):
                self.assertEqual(c.weight(c.paths(t),n),(n*(n-1))**t)

    def test_nonopening_tie(self):
        row=c.Column(1,(2,2,1),(1,2),0)
        # Deliberately invalid truth. No valid pair sequence transfers the
        # token to one of two indistinguishable background sites. The
        # checker must reject this manufactured target even if maximal.
        for e in range(4):
            self.assertFalse(c.correct(c.goal(row,c.rank((1,3,2))),e))
        self.assertFalse(direct.winner("132",1,(1,2,2),(1,2),"3003"))

    def test_each_prefix(self):
        reps=c.prefix()
        self.assertEqual(set(reps),{"3212","1323","2131","2133"})
        for x in reps.values():
            for y in reps.values():
                self.assertTrue(x==y or any(a>b for a,b in zip(x,y,strict=True)))
        for k,x in reps.items():
            expected=tuple(int(direct.accepted(k,z.a,z.b,z.truth))for z in c.paths(3))
            self.assertEqual(c.extend(x),expected)

    def test_newton(self):
        for name,v in opt.KEEP.items():
            coeff=c.change(v,8)
            self.assertEqual(tuple(x*c.factorial(k) for k,x in enumerate(coeff)),direct.newton(v))
            for n in [8,9,10,14,37,100]:
                self.assertEqual(sum(q*perm(n-8,k)for k,q in enumerate(coeff)),c.units(v,n))
        self.assertFalse(opt.dominate(opt.KEEP["3212"],opt.KEEP["2131"]))
        self.assertTrue(opt.dominate(opt.KEEP["2131"],opt.KEEP["3212"]))

    def test_two_real(self):
        for n in range(2,65):
            top,d,*_=rates.values(n)
            moved=1-F((n-2)**2,n**2)
            self.assertEqual(1-(1-top)/moved,F(n,2*(n-1)))
            # At least one swap, but two consecutive equal pairs
            # multiply to the identity and create no displaced endpoints.
            m=comb(n,2)
            fix=F(1,n)+F(n-1,n)*(1-F(2,n-1))**2
            self.assertEqual(fix+F(2,n)*(1-F(1,m)),top)

    def test_branch(self):
        self.assertEqual(rates.boundary(8),F(14,15))
        self.assertEqual(rates.boundary(12),F(11,15))
        for n in (8,9,16,25,29,32,1536,2**30):
            for q,key in ((F(1,2),"early"),(rates.boundary(n),"both"),(F(1),"late")):
                vals=rates.curve(n,q)
                self.assertEqual(vals["decision"],key)
                self.assertLess(F(vals["all_move"]),F(vals["last_move"]))
                self.assertGreater(F(vals["all_move"]),0)
        self.assertEqual(rates.curve(8,F(3,4))["decision"],"early")
        self.assertEqual(rates.curve(12,F(3,4))["decision"],"late")

    def test_repair_not_identity(self):
        d=direct.enumeration(3,7)
        # Initial site touched on all three dates. Its own contacts alone
        # cannot tell whether it received the token on the last date.
        truth={g[-1]==0 for a,b,g in d if a==7}
        self.assertEqual(truth,{True,False})

    def test_explicit_loss(self):
        best=[r for r in direct.read("best") if r["prefix"]=="end"][0]
        record=direct.read("three_end")
        other=next(q for q in record if q["order"]!=best["order"]and
                   direct.coefficients(q)!=direct.coefficients(best))
        self.assertFalse(direct.compare(direct.coefficients(other),direct.coefficients(best)))

    def test_bad_certificate(self):
        sample=[[]for _ in range(8)]
        for x in c.paths(3):
            sample[x.a].append((x.b,x.truth,x.w))
        record=direct.read("three_end")[0]
        direct.audit_order(record,sample)
        with self.assertRaises(AssertionError):
            direct.audit_order(dict(record,d1="0",d6="0"),sample)


if __name__=="__main__":unittest.main()
