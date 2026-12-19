"""Distinguish earlier grading of an electrical trace from input labels."""
from pathlib import Path
from types import SimpleNamespace
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from book_cell import make
from book_spine import active,extra,electrical,DELAY
from book_stream import ANSWER
from spine_labels import labels


class SpineTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(619)

    def test_labels(self):
        user=[1,8,9,10,3]
        def reply(*values):
            return [2]+[v+ANSWER for v in (*values,3)]
        words=[b""]*8+[b"please",b" to",b"wer",b" belltower",b" the",b" tower",b" lamp"]
        a=[0]+user+reply(11,12,13,14)+[1,14,3]+reply(14,9,10)+[0,1,8,3]+reply(14)
        tags=labels(np.array(a,dtype=np.uint16),words)
        # Exact whole words, never a suffix, earlier answer, future lesson
        # or a word transferred across a new visit.
        self.assertEqual(np.flatnonzero(tags).tolist(),[9,16,17])

    def test_delay(self):
        s=torch.full((2,15),ANSWER+11)
        s[0,4]=3+ANSWER
        flags=torch.ones_like(s,dtype=torch.bool)
        rows=active(s,flags)
        self.assertEqual([r.nonzero().ravel().tolist() for r in rows],[[5,6],list(range(7))])
        self.assertEqual(DELAY,8)

    def test_spelling(self):
        z=torch.eye(12)
        v=z[8].view(1,1,-1)
        related=torch.arange(12)
        related[8]=9
        related[9]=8
        cost=lambda i:electrical(v,z,related,torch.tensor([[i]])).item()
        self.assertAlmostEqual(cost(8),cost(9))
        self.assertLess(cost(8),cost(10))

    def test_gradient_time(self):
        net=SimpleNamespace(grid=torch.eye(12),related=torch.arange(12))
        row=torch.full((1,13),ANSWER+10)
        marks=torch.zeros_like(row,dtype=torch.bool)
        marks[0,10]=True
        for k,j in (("fleck",10),("spine",2)):
            light=torch.randn(1,13,12,requires_grad=True)
            y=torch.randn(1,13,12,requires_grad=True)
            loss=extra(k,net,y,light,row,marks)
            loss.backward()
            changed=lambda t:t.grad.abs().sum(-1)[0].nonzero().ravel().tolist()
            self.assertEqual(changed(light),[j])
            self.assertEqual(changed(y),[10])
            self.assertEqual(float(extra(k,net,y,light,row,~torch.ones_like(marks)).detach()),0.)

    @torch.no_grad()
    def test_projection(self):
        net=make("glint",fast=False)
        x=torch.tensor([[0,1,451,328,3,2,672,842,3]])
        for matrix in (net.couple,net.spread,net.intensity):
            matrix.weight.normal_(0.,.03)
        a,p=net(x)
        b,q,light=net.observe(x)
        self.assertTrue(torch.equal(a,b))
        for aa,bb in zip(p,q,strict=True):
            self.assertTrue(all(torch.equal(t,u) for t,u in zip(aa,bb,strict=True)))
        self.assertEqual(light.shape,(1,9,128))


if __name__=="__main__":
    unittest.main()
