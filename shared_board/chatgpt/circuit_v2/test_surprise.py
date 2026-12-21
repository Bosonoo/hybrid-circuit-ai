import unittest
from surprise_cases import OBJECTS,streams,item,grade,DECODERS
from surprise_scores import decision,score,counts,SIZE


class TestSurprise(unittest.TestCase):
    def test_hidden(self):
        a=item("Ilona",1,0)
        b=item("Ilona",1,3)
        for k in ("index","form","open","salt","cancel"):
            self.assertEqual(a[k],b[k])
        self.assertNotEqual(a["named"],b["named"])
        self.assertEqual(len({v for i in (1,2,3) for j in range(24) for v in streams(i,j)}),144)

    def test_valid(self):
        for j,x in enumerate(OBJECTS):
            y="Ilona found the "+x+"."
            self.assertEqual(grade("Ilona",y,True)["item"],j)
            self.assertFalse(grade("Ilona",y,False)["exact"])
            self.assertFalse(grade("Ilona",y+" ",True)["exact"])
            self.assertFalse(grade("Ilona",y.replace("Ilona","Ila"),True)["exact"])
        self.assertTrue(grade("Ilona","Ilona found the gift.",True)["other"])

    def test_two_draws(self):
        r=item("Ilona",2,1)
        v=dict(menu=[.92,.03,.03,.02],observed=1,initial=0,identical=1,first_scores="sample")
        for j,k in enumerate(DECODERS):
            v[k]=grade("Ilona","Ilona found the "+OBJECTS[j]+".",True)
        self.assertEqual(score(r,"open",v)["distinct"],1)
        self.assertEqual(score(r,"named",v)["distinct"],0)
        self.assertEqual(score(r,"named",v)["greedy"],0)
        result=counts([score(r,"open",v)])
        self.assertEqual(result["recognised"],1)
        self.assertEqual(score(r,"open",dict(v,observed=0))["distinct"],0)

    def test_wait(self):
        x=dict(menu=[.29,.29,.30,.12],observed=1,initial=2,identical=1)
        y=score(item("Ilona",0,1),"cancel",x)
        self.assertFalse(y["can_write"])
        a=dict(greedy=12,recognised=3,distinct=8)
        c=counts([y]*SIZE)
        self.assertEqual(decision(a,a,c)["passed"],1)
        self.assertEqual(decision(a,a,dict(c,wait=15))["passed"],0)
        self.assertEqual(decision(dict(a,distinct=7),a,c)["passed"],0)
