"""Targeted pre-fit checks. No private training data needed."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import provenance_cases as deck
import provenance_cell as c
import provenance_grade as grade
import provenance_checked as reviewed


def say(w):
    return dict(text=w,reason="end",ids=[4],blocked=0)


class Checks(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(deck.lock(),"b0e89805bb0c8694cb0b465e6c561a6bdfd1befd2d9178e0c1d4a10ce1159d87")
        self.assertEqual(deck.messages("word","unseen","suggest")[2],
                         deck.messages("word","unseen","commit")[2])
        with self.assertRaises(ValueError):
            deck.messages("name","order","suggest")

    def test_dead_end_and_swap(self):
        opening={"0":[say("Ted")],"1":[say("Kay")]}
        t={"own":say("Ted"),"other":say("Kay"),"blank":say("Jo"),"direct":say("Jo")}
        probe=lambda ack,side:deck.evaluate("word",0,opening,0,side,say(ack),None,t)
        self.assertEqual(probe("OK","suggest")["follows"],1)
        self.assertEqual(probe("OK","commit")["own"],0)
        self.assertEqual(probe("No","suggest")["own"],0)
        opening["0"][0]=say("No name")
        self.assertFalse(probe("OK","suggest")["eligible"])

    def test_access_only_after_decision(self):
        class Writer:
            def admit(self,stage,ok,get):
                return [get(j) for j,k in enumerate(ok) if k.item()]
        seen=[]
        def fetch(j):
            seen.append(j)
            return -999.
        x=torch.zeros(deck.N,c.SIZE,dtype=torch.float64)
        x[1::2,0]=1.
        w=[1.]+[0.]*(c.BASE+c.D)
        z,y=c.decision(Writer(),None,x,w,fetch)
        self.assertEqual(seen,list(range(1,deck.N,2)))
        self.assertEqual(len(y),6)
        self.assertTrue(torch.equal(x[:,0],z))

    def test_trace(self):
        s=((torch.ones(12,128),),)
        z=c.update(None,s)
        self.assertTrue(torch.equal(z,torch.full_like(z,.5)))
        self.assertTrue(torch.equal(c.update(z,s),torch.full_like(z,.75)))
        self.assertEqual(float(z.max()),.5)

    def test_practice(self):
        keys=[(a,d,f,b,j) for a in deck.MODES for d in deck.DRAWS for f in deck.TRAIN
              for b in deck.BRANCHES for j in range(deck.N)]
        x=torch.zeros(len(keys),c.SIZE,dtype=torch.float64)
        x[:,-1]=torch.arange(len(keys))%2
        y=x[:,-1]*2-1
        out=c.fit(keys,x,y,3)
        self.assertGreater(out["changes"],0)
        self.assertLess(out["changes"],len(keys))
        ret=c.compute(x[:12],out["weights"],[0.]*8,x[:12].flip(0))
        self.assertTrue(torch.equal(ret["slow"]>0.,y[:12]>0.))
        self.assertTrue(torch.equal(ret["slow"].flip(0),ret["swap"]))
        self.assertTrue(torch.equal(ret["slow"],ret["certainty"]))
        self.assertTrue(bool((ret["current"]<0).all()))
        self.assertEqual(len(ret),len(deck.ROUTES))

    def test_route_counts(self):
        weights={k:[0.]*(c.BASE+1 if k=="short" else c.BASE+c.D+1) for k in c.BODIES}
        weights["slow"][-2]=1.
        batch=[]
        for a in deck.FRESH:
            for d in deck.DRAWS:
                for f in deck.TEST:
                    for b in deck.BRANCHES:
                        for j in range(deck.N):
                            s=int(b=="suggest")
                            z=2*s-1
                            values=dict(collision=0,actual=z,proof="x",began="x",edit="x",twin="x",light="x",
                                        own=s,direct=1-s,advantage=z,follows=s,valid=1,eligible=1,
                                        ack=1,prepared=1,own_old=1,direct_old=0)
                            batch.append(((a,d,f,b,j),[0.]*(c.SIZE-1)+[float(z)],values))
        msg,gate=reviewed.measure(batch,weights,[0.]*8)
        self.assertIn('same_spelling',msg['cases'][0])
        self.assertIn('collision',msg['cases'][0])
        self.assertNotIn('same_spelling',batch[0][-1])
        self.assertEqual(gate["joint"],1)
        for f in msg["frames"]:
            self.assertEqual(f["both"],48)
            self.assertEqual(f["swap"],0)
            self.assertEqual(f["separated"],48)
            self.assertEqual(f["repairs"],48)
            self.assertEqual(f["spoiled_edit"],0)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
