"""BOOKPLATE tests with no prior checkpoint and no training."""
import unittest
import torch
import numpy as np
from bookplate_cases import practice,displays,scene,lock,WIDTH,HEIGHT,sheet
from bookplate_cell import Visitor,Reader,Bound,fields,question,H,LIGHT,C,SCOPE,P
from bookplate_train import LOCK
from bookplate_world import Reading
from book_cell import VOCAB


class TinyLabels:
    def decode(self,seq):
        return (" Ada"," sees"," a"," new"," sail",".","sun")[seq[0]%7]


class Study(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(505)
        self.reader=Reader(TinyLabels())

    def test_frozen(self):
        self.assertEqual(lock(),LOCK)
        self.assertEqual(len(list(displays())),144)
        self.assertEqual(len(sheet("abc\n"*100)),WIDTH*HEIGHT)
        for i in (1,2,3):
            rows=practice(i)[1]
            self.assertEqual(sum(not q["body"] for q in rows),255)
            self.assertEqual(len({d["prompt"] for d in rows}),36)

    def test_hidden(self):
        font=np.random.default_rng(12).integers(0,255,size=(6,95,16,8),dtype=np.uint8)
        a,b=[Reading(font,scene(17),"Read",body) for body in ("cat","car")]
        self.assertTrue(np.array_equal(a.frame(),b.frame()))
        for screen in (a,b):
            key=screen.labels.index(2)
            screen.x,screen.y=screen.tiles[key]
            screen.step(np.array([0.,0.,1.]))
            self.assertFalse(screen.viewing)
            screen.step(np.zeros(3))
            self.assertTrue(screen.viewing)
            self.assertEqual(screen.choices,[2])
            self.assertFalse(screen.down)
        self.assertFalse(np.array_equal(a.frame(),b.frame()))

    def test_no_future(self):
        class Body:
            embedding=torch.nn.Embedding(VOCAB,256)
        ids=torch.tensor([[0,1,9,8,3,4,4,4]])
        v=torch.randn(1,ids.shape[1],256)
        for kind in ("live","input"):
            x=question(Body,ids,v,self.reader.shape,kind)
            y=question(Body,ids[:,:5],v[:,:5],self.reader.shape,kind)
            for s,t in zip(x,y,strict=True):
                self.assertTrue(torch.allclose(s,t,atol=1.e-6))
        x=question(Body,ids,v,self.reader.shape,"input")
        y=question(Body,ids,v+4.,self.reader.shape,"input")
        self.assertTrue(all(torch.equal(i,j) for i,j in zip(x,y,strict=True)))

    def test_blank_and_span(self):
        z=torch.randn(1,SCOPE)
        empty=torch.zeros(1,2,LIGHT+C)
        race,held=self.reader.attend(z,empty)
        self.assertEqual(race.argmax(-1).item(),2)
        self.assertEqual(float(held.detach().norm()),0.)
        frame=torch.zeros(1,5,LIGHT+C)
        frame[0,1,2*H:LIGHT]=self.reader.shape[8]
        frame[0,1,LIGHT:]=self.reader.code[8]
        with torch.no_grad():
            self.reader.shunt.bias.fill_(-1000.)
        race,held=self.reader.attend(z,frame)
        self.assertEqual(race.argmax(-1).item(),1)
        self.assertTrue(torch.equal(held[0,0],self.reader.code[8]))
        self.assertEqual(self.reader.current(held,torch.ones(1,1)).argmax().item(),3)
        self.assertEqual(int(self.reader.current(held,torch.full((1,1),P)).count_nonzero()),0)


if __name__=="__main__":
    unittest.main()
