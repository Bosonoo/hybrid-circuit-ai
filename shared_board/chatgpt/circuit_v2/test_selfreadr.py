"""Route matching and ordering tests. No local checkpoints needed."""
import unittest
from selfreadr_run import WORDS,PRIMARY,task,s
from selfread_scores import match,check


class RouteTests(unittest.TestCase):
    def test_visibility(self):
        self.assertTrue(all(len(a)<=68 for a in WORDS))
        self.assertTrue(all(all(v not in q.lower() for v in ("read","page","note","saved","file"))
                            for q in WORDS))
        self.assertEqual(PRIMARY,12)
        self.assertEqual(len(WORDS),20)
        for n in range(len(WORDS)):
            self.assertEqual(task(n)["check"],WORDS[n])
            self.assertEqual(task(n)["index"],s.screen(n%3)["index"])

    def test_avoid_cherry_picking(self):
        t=[dict(j=j,image="same" if j!=4 else "different",direct=int(j in (0,3,5)),
                offered=int(j!=1),eligible=int(j!=2)) for j in range(8)]
        self.assertEqual(s.pairs(t[::-1]),[(0,6),(3,7)])
        a=dict(known=1,chat=1,kept=1)
        b=dict(need=1,file=1,help=1,strict=1)
        c=dict(**match({0:a,6:b},0,6),switched=1)
        self.assertFalse(check([c]*11)["selective"])
        self.assertTrue(check([c]*12)["selective"])
        self.assertTrue(check([c]*12)["influence"])
        b["file"]=0
        b["help"]=b["strict"]=0
        d=dict(**match({0:a,6:b},0,6),switched=0)
        self.assertFalse(check([c]*8+[d]*4)["selective"])
