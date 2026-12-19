"""Verify role, split, controlled intervention and plateau rules."""
import unittest
from collections import Counter
from itertools import islice
from random import Random
import re
import book_cast as c
from cast_scores import compare


class Trials(unittest.TestCase):
    def test_role_assignment(self):
        seen=Counter()
        r=Random(c.SALT+697)
        for _ in range(800):
            batch=list(c.quartet(r))
            self.assertEqual(len(batch),4)
            self.assertEqual(len({tuple(v) for _,v,_,_ in batch}),4)
            kind=batch[0][0]
            seen[kind]+=1
            self.assertEqual(len({s for _,_,s,_ in batch}),2)
            self.assertNotIn(frozenset(s for _,_,s,_ in batch),c.FORBIDDEN)
            if kind!="revise":
                self.assertEqual(len({(s,n) for _,v,s,n in batch}),4)
            for kind,visit,role,name in batch:
                self.assertIn(name,visit[-1][1])
                self.assertIn(role,visit[-2][1])
                self.assertTrue(any(name in t for p,t in visit if p=="user"))
                if kind=="stop":
                    self.assertIn(visit[1][1],c.STOP)
        self.assertEqual(set(seen),{"same","later","line","ask","revise","stop"})

    def test_held(self):
        stats=Counter()
        for v in islice(c.samples("castclean",stats),900):
            words=set(re.findall("[a-z]+"," ".join(t for _,t in v).lower()))
            self.assertFalse(c.SKIP&words)
            self.assertFalse(any(p<=words for p in c.FORBIDDEN))
            self.assertTrue(all(c.key(t) not in c.HELD for role,t in v if role=="user"))
        self.assertGreater(stats["prior"],200)
        self.assertGreater(stats["line"],15)

    def test_promotion(self):
        def row(condition,role,gap,steps=12000):
            k=dict(seed=1,size="medium",alphabet="a",origin="b",batch=16,length=256,peak=.00036,
                   target=12000,clip=1,optimizer="adam",brief=True,stop=3,interval=1000,precision="bf",
                   count=17942432,parts="2,1,3",answers=True,warm=250,weave=True,shares=[5,3,8],
                   data="x",kind=condition)
            return dict(config=k,info=dict(last=steps,replay=40960),mixed=450,fresh=160,scope=gap,
                        old=set(),extra=set(),scope_risks=set(),broad=0,quartets=role)
        parent=row("drain",3,150)
        self.assertFalse(compare(row("rivet",6,170),parent)["numeric"])
        self.assertFalse(compare(row("rivet",7,169),parent)["numeric"])
        self.assertFalse(compare(row("rivet",7,170,6000),parent)["numeric"])
        self.assertTrue(compare(row("rivet",7,170),parent)["numeric"])
