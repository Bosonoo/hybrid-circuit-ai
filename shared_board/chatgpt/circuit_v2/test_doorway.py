import unittest
import torch
from types import SimpleNamespace
import numpy as np
from doorway_cell import Front,Threshold,WIDTH,header,features,doors
from doorway_world import Menu
from doorway_cases import lock,deck,scene
from doorway_train import LOCK
from keyway_cell import locate
from unittest.mock import patch


class Access(unittest.TestCase):
    def setUp(self):
        self.paper=np.zeros((2,95,16,8),np.uint8)

    def test_locked(self):
        self.assertEqual(lock(),LOCK)
        self.assertEqual(len(list(deck(False))),1536)
        self.assertEqual(len(list(deck(True))),288)

    def test_card_pixels(self):
        for i in range(9):
            w=Menu(self.paper,scene(i),"A question")
            other=Menu(self.paper,scene(i),"A question","mirror")
            with patch("doorway_cell.align",return_value=np.arange(3)):
                q,_=doors(None,w.frame())
            self.assertEqual(sorted(w.tiles),sorted(tuple(t) for t in q))
            self.assertNotEqual(other.labels,w.labels)
            self.assertEqual(header(w.frame()),0)
            self.assertIsNotNone(locate(w.frame()))
            w.x,w.y=w.tiles[1]
            w.step([0.,0.,.9])
            self.assertEqual(w.opened,-1)
            w.step([0.,0.,0.])
            self.assertEqual(w.opened,w.labels[1])
            self.assertEqual(header(w.frame()),1)
            self.assertFalse(w.down)
            self.assertFalse(w.focus)

    def test_cancel(self):
        w=Menu(self.paper,scene(1),"A question","withdraw")
        for i in range(10):
            w.step([0.,0.,0.])
        self.assertEqual(header(w.frame()),-1)
        q=Front.__new__(Front)
        cmd,s=q.move(w.frame(),Threshold(None,torch.zeros(3),0,0))
        self.assertFalse(cmd.any())
        self.assertTrue(s.closed)

    def test_independent(self):
        x=torch.tensor([[0,1,13,80,90,3,4,4],[0,1,8,41,75,12,3,4]])
        net=SimpleNamespace(embedding=torch.nn.Embedding(100,256))
        v=torch.randn(2,8,256)
        a=features(x,v,net,"live")
        b=features(x,v,net,"input")
        self.assertEqual(a.shape,(2,WIDTH))
        self.assertFalse(torch.equal(a,b))
        changed=v.clone()
        changed[x<8]=7.
        torch.testing.assert_close(a,features(x,changed,net,"live"))
        torch.testing.assert_close(b,features(x,-v,net,"input"))

    def test_repeated_key_abstain(self):
        app=Front.__new__(Front)
        app.w=None
        w=Menu(self.paper,scene(2),"A question","double")
        with patch("doorway_cell.align",return_value=np.array([55,55,55])):
            cmd,t=app.move(w.frame(),Threshold(None,torch.tensor([.8,.1,.1]),0,0))
            self.assertFalse(cmd.any())
            self.assertEqual(t.closed,4)

    def test_swap_before_contact(self):
        w=Menu(self.paper,scene(0),"A question","shift")
        before=list(w.labels)
        for _ in range(10):
            w.step([0.,0.,0.])
        self.assertEqual(before[1:]+before[:1],w.labels)
        self.assertEqual(w.choices,[])


if __name__=="__main__":
    unittest.main()
