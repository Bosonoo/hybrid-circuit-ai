"""Checks for the synthetic keyboard. No command can reach an OS device."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import unittest
import numpy as np
import torch

import contract as io
import keyworld as w
import ktask as k
import checkpoint as ck
from focus import Focus


class KeyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ck.initialise(1)
        cls.model=Focus(1).eval()
        cls.deck=w.Deck("cpu")
        cls.task=w.make(k.subjects(5400019)[:8],5400019,"standard","cpu")

    def test_matrix_roundtrip(self):
        mapping,rev=w.matrix()
        self.assertTrue(np.array_equal(mapping[rev[:,1],rev[:,0]],np.arange(95)))
        self.assertEqual(tuple(rev[0]),(io.KEYS.index("Space"),0))
        self.assertEqual(tuple(rev[ord("?")-32]),(io.KEYS.index("Slash"),1))
        self.assertEqual(tuple(rev[ord("1")-32]),(io.KEYS.index("1"),0))
        self.assertEqual(mapping[0,io.KEYS.index("Tab")],-1)

    def test_cases(self):
        sets=[k.subjects(o) for o in k.ORIGINS]
        self.assertEqual(len(set(x for rows in sets for x in rows)),2100)
        self.assertEqual(set(map(len,sets[1])),set(range(1,33)))
        self.assertEqual(set(b"".join(sets[1])),set(range(95)))

    @torch.no_grad()
    def test_label_and_future_invariance(self):
        a=self.task
        b=a._replace(ink=a.ink.clone(),drop=a.drop+22)
        b.ink[:,1:]=(b.ink[:,1:]+53)%95
        s=w.start(self.model,a)
        u,*_=self.deck.observe(a,s)
        v,*_=self.deck.observe(b,s)
        self.assertEqual(ck.differences(u,v),0)
        result=self.model.tick(u,s.live)
        different=a.ink.clone()
        different[:,0]=13
        hidden=self.deck.teacher.clone()
        try:
            self.deck.teacher.fill_(0)
            altered=self.model.tick(v,s.live)
        finally:
            self.deck.teacher.copy_(hidden)
        self.assertEqual(ck.differences(result,altered),0)

    @torch.no_grad()
    def test_visible_letter_only(self):
        t=self.task
        s=w.start(self.model,t)
        obs,*_=self.deck.observe(t,s)
        other=t._replace(ink=(t.ink+1)%95)
        alt,*_=self.deck.observe(other,s)
        p,_=self.model.retina.sample(obs,s.live.retina)
        q,_=self.model.retina.sample(alt,s.live.retina)
        x=self.model.currents(obs,p,s.live)
        y=self.model.currents(alt,q,s.live)
        self.assertTrue(torch.equal(x[:,:64],y[:,:64]))
        self.assertTrue(torch.equal(x[:,192:],y[:,192:]))
        self.assertTrue((x[:,64:192]!=y[:,64:192]).any(1).all())
        self.assertEqual(self.model.retina.checks.shape,(1024,2))

    @torch.no_grad()
    def test_teacher_and_repeat(self):
        # A tiny dummy circuit supplies idle levels. Only the practice
        # teacher is evaluated here. The untrained learner never types.
        class Silent:
            def tick(sub,obs,live):
                b=obs.keys
                z=b.new_zeros
                n=len(b)
                out=io.Output(z(n,5),z(n,2),z(n,5),z(n,io.K+1),z(n,4),z(n,1))
                return out,live,type("View",(),{"optical":z(n,1)})()
        word="Zz11!!< A"
        t=w.make([bytes(ord(c)-32 for c in word)]*8,5510019,"standard","cpu")
        s=w.start(self.model,t)
        hits=[]
        for j in range(60):
            s,y,_=w.step(Silent(),self.deck,t,s,torch.zeros(8,dtype=torch.bool),train=True)
            hits.append(y)
        trace=torch.stack(hits,1)
        self.assertTrue(torch.equal(s.echo,t.ink))
        self.assertTrue(torch.equal(s.counter,t.length))
        self.assertEqual(int(trace[:,:,2].sum()),0)
        self.assertEqual(int(trace[:,:,6].sum()),2)
        self.assertEqual(int(trace[:,:,8].sum()),0)
        self.assertFalse(s.body.keys.bool().any())
        # Wrong but printable physical key must advance and stay wrong.
        row=w.start(self.model,t)
        row=row._replace(when=t.start)
        bad=t._replace(drop=t.drop-19)
        saved=self.deck.teacher.clone()
        try:
            self.deck.teacher[:,0]=io.KEYS.index("x")
            self.deck.teacher[:,1]=0
            row,history,_=w.step(Silent(),self.deck,bad,row,torch.zeros(8,dtype=torch.bool),train=True)
        finally:
            self.deck.teacher.copy_(saved)
        self.assertTrue(row.counter.eq(1).all() and history[:,8].all())
        self.assertTrue(row.echo[:,0].eq(ord("x")-32).all())

    @torch.no_grad()
    def test_inactive_releases(self):
        t=w.make(k.subjects(5400019)[:8],5400019,"wrong","cpu")
        s=w.start(self.model,t)
        s.body.keys[:,0]=s.body.keys[:,io.K]=1.
        after,trace,_=w.step(self.model,self.deck,t,s,torch.ones(8,dtype=torch.bool))
        self.assertTrue(trace[:,11].all())
        self.assertFalse(after.body.keys.bool().any() or trace[:,1].any())
        self.assertTrue(torch.equal(s.counter,after.counter))


if __name__=="__main__":
    unittest.main()
