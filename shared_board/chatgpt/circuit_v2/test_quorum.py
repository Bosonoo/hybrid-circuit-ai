"""One bad consequence must not overwrite a repeated, verified sample."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from torch.nn import functional as F
import contract as io
from quorum import update,Pedestal,Quorum
import quorum_world as w
import quorum_test as q
from paper_window import Pad
from runtime import tensors


class Agreement(unittest.TestCase):
    def test_sequences(self):
        a,b,c=torch.eye(8)[:3]
        for observations,expect in (("a",None),("ab",None),("aba",a),("baa",a),("aab",a),
                                    ("aabb",b),("aaab",a),("abb",b),("abc",None),("bbcc",c)):
            bank=torch.zeros(2,95,8)
            history=torch.zeros(2,2,95,8)
            event=torch.zeros(2,95,dtype=torch.bool)
            event[1,7]=True
            for item in observations:
                sensor={"a":a,"b":b,"c":c}[item].expand_as(bank)
                bank,history=update(bank,history,sensor,event)
            self.assertFalse(bank[0].any() or history[0].any())
            self.assertEqual(float(bank.sum()),0. if expect is None else 1.)
            if expect is not None:
                self.assertTrue(torch.equal(bank[1,7],expect))
            same,seen=update(bank,history,torch.randn_like(bank),~torch.ones_like(event))
            self.assertTrue(torch.equal(same,bank) and torch.equal(seen,history))

    def test_brightness(self):
        one=F.normalize(torch.ones(1,95,8),dim=2)
        h=torch.stack((one,one),1)
        event=torch.ones(1,95,dtype=torch.bool)
        for change,ok in ((1.e-6,True),(.01,False)):
            live,_=update(one*0,h,one+change,event)
            self.assertEqual(bool(live.any()),ok)

    def test_actual_optics_occupancy(self):
        # Use the same compression method as real lesson effects, including space.
        from tile_eye import TileContacts
        mock=type("Mock",(),{"tile_basis":torch.full((1,8,16),1./16)})()
        self.assertIs(Pedestal.compress,TileContacts.compress)
        self.assertIs(Quorum.compress,TileContacts.compress)
        x=TileContacts.compress(mock,torch.zeros(95,128))[None]
        self.assertTrue((x==.1).all())
        curr=torch.zeros_like(x)
        old=torch.zeros(1,2,95,8)
        on=torch.ones(1,95,dtype=torch.bool)
        for floor,correct in ((Quorum.floor,False),(Pedestal.floor,True)):
            a,b=update(curr,old,x,on,floor)
            self.assertFalse(a.any())
            c,_=update(a,b,x,on,floor)
            self.assertEqual(torch.equal(c,x),correct)

    def test_decks(self):
        pad=Pad("cpu")
        deck=w.classroom(pad)
        self.assertTrue(torch.equal(deck.atlas[:6],pad.atlas))
        for face,diff in ((6,2),(7,26)):
            self.assertEqual(int((deck.atlas[face]!=pad.atlas[2]).flatten(1).any(1).sum()),diff)
        practice=[]
        for i in range(3):
            task=w.curriculum(deck,i)
            self.assertEqual(len(task.delay),44)
            self.assertEqual(int(task.delay.sum()),4 if i==1 else 0)
            self.assertTrue(torch.equal(task.copies,task.copies[:4].repeat(11,1)))
            practice.extend(task.copies[:4].tolist())
        self.assertEqual(len(set(map(tuple,practice))),12)
        self.assertEqual(len(list(w.checks())),18)
        self.assertEqual(len(q.targets()),100)

    def test_state(self):
        b=io.rest(torch.rand(4,2))
        r=q.untensor(b,list(tensors(b)))
        self.assertTrue(all(torch.equal(a,z) for a,z in zip(r,b,strict=True)))
        with self.assertRaises(AssertionError):
            q.untensor(b,list(tensors(b))+[torch.zeros(1)])


if __name__=="__main__":
    unittest.main()
