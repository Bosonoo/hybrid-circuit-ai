"""No trained parameters or PyTorch needed for these checks."""
from decimal import Decimal as D,localcontext
from fractions import Fraction as F
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import gapwire as g
import masswire_bound as ref


class Verify(unittest.TestCase):
    def test_tables(self):
        with localcontext()as ctx:
            ctx.prec=115
            for j,row in enumerate(g.LADDER):
                for k,b in enumerate(row):
                    y=(-D(k)/(256**j)).exp()*g.P
                    self.assertLessEqual(b,y)
                    self.assertLess(y,b+766)

    def test_midpoints(self):
        rng=random.Random(53812)
        with localcontext()as ctx:
            ctx.prec=93
            for i in (*range(-161,162),*(rng.randrange(-160,160)for k in range(350))):
                x=i*g.S+rng.randrange(g.S)
                a,b=g.sigmoid((x,x))
                u,v=ref.logistic(x)
                y=D(g.S)/(1+(-D(x)/g.S).exp())
                self.assertLessEqual(max(a,u),y)
                self.assertGreaterEqual(min(b,v),y)
                self.assertLessEqual(b-a,2)

    def test_boxes(self):
        rng=random.Random(31924)
        with localcontext()as ctx:
            ctx.prec=93
            for i in range(180):
                x=rng.randrange(-12*g.S,12*g.S)
                y=x+rng.randrange(1<<rng.randrange(1,164))
                a,b=g.sigmoid((x,y))
                for k in (x,y):
                    r=D(g.S)/(1+(-D(k)/g.S).exp())
                    self.assertLessEqual(a,r)
                    self.assertGreaterEqual(b,r)

    def test_input_schedule(self):
        t=g.signals(g.public.t.make()[19])
        self.assertEqual(len(t),12)
        for tick,a in enumerate(t):
            for j,row in enumerate(a):
                self.assertEqual(sum(row[2:]),1)
                if tick%4==3:self.assertTrue(row[-1])
                elif tick<3:self.assertEqual(bool(row[0]),not j)
                else:
                    self.assertEqual(bool(row[1]),j in ((1,2)if tick<=6 else(0,1)))
                    self.assertTrue(row[3])

    def test_mixed_weights(self):
        for n in range(6,25):
            for j in range(11):
                a,b,c,d=g.schedules(n,profile=j)[5]
                self.assertEqual(a+4*b+c,d)
                self.assertGreater(c,0)
                x,y=(j,j)if j<9 else ((8,0)if j==9 else(0,8))
                for k,r in ((a,x),(b,y)):
                    self.assertEqual(F(k,d),F(8-r,8*n)+F(r,48))
                for t,v in enumerate(g.schedules(n,1<<j)):
                    self.assertEqual(v,(1,1,1,6)if t==j else (1,1,n-5,n))

    def test_outward_mix(self):
        rng=random.Random(26874)
        for n in range(6,25):
            for j in range(11):
                row=tuple(sorted((rng.randrange(g.S),rng.randrange(g.S)))for _ in range(6))
                a,b,c,d=g.schedules(n,profile=j)[5]
                lo,hi=g.mix(row,(a,b,c,d))
                for k in (0,1):
                    v=[z[k]for z in row]
                    y=v[5]+F(a,d)*(v[0]-v[5])+F(b,d)*sum(r-v[5]for r in v[1:5])
                    self.assertLessEqual(lo,y)
                    self.assertLessEqual(y,hi)

    def test_gap(self):
        d=g.S//g.MAX
        z=(g.ZERO,)*5
        self.assertEqual(g.classify(z+((d,d),),6)[0],"x")
        self.assertEqual(g.classify(z+((d+1,d+1),),6)[0],"f")
        self.assertEqual(g.classify(z+((d,d+1),),6)[0],"u")
        self.assertEqual(g.classify(z+(g.ONE,),7)[0],"x")
        self.assertEqual(g.classify((g.ONE,)+z,15)[0],"a")
        self.assertEqual(g.classify(z+(g.ZERO,),7)[0],"x")

    def test_schedules(self):
        class Idle:
            def cell(self,a,m,h,signal):return a
        signals=[g.signals(t)for t in g.public.t.make()]
        example={k:"x"*36 for k in ("open","first","second")}
        a=g.program(Idle(),"switch",23,2,example,signals,False)
        b=g.program(Idle(),"switch",23,2,example,signals,True)
        self.assertEqual(a,b)
        self.assertEqual(a["votes"],"x"*108)
        self.assertEqual(a["errors"]+a["unknown"]+a["spread"],0)
        self.assertEqual(a["slack"],10**9)
        example["first"]="a"+"x"*35
        b=g.program(Idle(),"switch",23,2,example,signals,True)
        self.assertEqual(b["errors"],1)


if __name__=="__main__":unittest.main()
