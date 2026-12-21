"""Synthetic route and read controls. No true test stories or learned weights."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import readin_grade as g


class Check(unittest.TestCase):
    def test_swapped(self):
        for s,r in g.g.HISTORIES:
            for a in (0,1):
                here=g.g.PLACES[s^a^r]
                alt=g.g.PLACES[s^a^r^1]
                score,ok=g.evaluate(a,1-a,s,r,2,
                   dict(own=here,twin=alt,late=g.g.COLOURS[a],direct=alt,empty=""))
                self.assertTrue(ok)
                self.assertEqual(score["own"]["restored"],1)
                self.assertEqual(score["late"]["colour"],1)
                self.assertEqual(score["direct"]["stale"],s)
                _,ok=g.evaluate(a,1-a,s,r,2,dict(own=here,twin=here,late="",direct="",empty=""))
                self.assertFalse(ok)

    def test_guard(self):
        scores={(k,q):dict(hit=9,stale=0) for k in g.OPTIONS for q in range(3)}
        scores["own",2]["hit"]=19
        visits=dict(own=4,direct=2)
        self.assertEqual(g.outcome(scores,visits,6)["promote"],1)
        self.assertEqual(g.outcome(scores,visits,5)["promote"],0)
        for k,q,v in (("empty",2,10),("direct",2,10),("own",0,5),("own",1,5)):
            old=scores[k,q]["hit"]
            scores[k,q]["hit"]=v
            self.assertEqual(g.outcome(scores,visits,6)["promote"],0)
            scores[k,q]["hit"]=old
        scores["own",1]["stale"]=1
        self.assertEqual(g.outcome(scores,visits,6)["promote"],0)

    def test_invalid(self):
        r,e=g.evaluate(-1,1,1,1,2,{k:"red" for k in g.OPTIONS})
        self.assertFalse(e)
        self.assertEqual(sum(v["valid"]+v["hit"]+v["stale"] for v in r.values()),0)

    def test_inspection(self):
        import torch
        import readin_run as m
        seen=[]
        class Dummy:
            def start(self,s):
                return s
            def see(self,s,lights,live):
                assert live and lights==list(range(m.N))
                return s+((torch.ones((m.N,2)),torch.zeros(m.N,1)),)
        initial=((torch.zeros(m.N,4),),)
        y=m.inspect(Dummy(),initial,lambda j:seen.append(j) or j)
        self.assertEqual(seen,list(range(m.N)))
        self.assertEqual(m.fingerprint(y[:-1]),m.fingerprint(initial))


if __name__=="__main__":
    unittest.main()
