"""Unit checks for the new conductances. No teacher at deployment."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from torch.nn import functional as F
import thread_world as w
from thread_memory import advance,partition,extend,PREVIOUS,EXTRA,VOCAB,ROWS,SITES


class Tests(unittest.TestCase):
    def setUp(self):
        self.key=extend(torch.zeros(2,PREVIOUS))
        self.end=torch.zeros(VOCAB)
        self.end[11]=1.

    def step(self,symbol,channel=None,active=True):
        port=torch.zeros(2,2*ROWS)
        if channel is not None:
            port[:,channel]=1.
        letter=F.one_hot(torch.tensor([symbol,(symbol+1)%VOCAB if symbol!=11 else symbol]),VOCAB).float()
        extra,drive,level=advance(self.key,port,letter,self.end,torch.full((2,),active))
        self.key=torch.cat((self.key[:,:PREVIOUS],extra),1)
        return drive.argmax(1).tolist(),level.flatten().tolist()

    def test_electrical_shift(self):
        self.assertEqual(EXTRA,3216)
        self.step(5,2)
        for v in (32,22,44,11,33):
            self.step(v)
        self.assertEqual(int(partition(self.key)[1].sum()),8)
        self.assertEqual(self.step(2,ROWS+2),([32,33],[1.,1.]))
        keep=self.key.clone()
        self.assertEqual(self.step(45,4,False)[1],[0.,0.])
        self.assertTrue(torch.equal(self.key,keep))
        self.assertEqual(self.step(32)[0],[22,23])
        self.assertEqual(self.step(22)[0],[44,45])
        self.assertEqual(self.step(44)[0],[11,11])
        self.assertEqual(self.step(11)[1],[0.,0.])
        self.assertEqual(self.step(32,ROWS+4)[1],[0.,0.])

    def test_replacement_and_interference(self):
        for address,values in ((0,[9,33,35,11]),(2,[7,6,11]),(0,[24,11])):
            self.step(42,address)
            for item in values:
                self.step(item)
        bank=partition(self.key)[1]
        self.assertEqual(int(bank[0,0].sum()),2)
        self.assertEqual(int(bank[0,2].sum()),3)
        self.assertEqual(self.step(42,ROWS)[0],[24,25])
        self.assertEqual(self.step(24)[0],[11,11])
        self.step(11)
        self.assertEqual(self.step(42,ROWS+2)[0],[7,8])

    def test_capacity_and_boundedness(self):
        for i in range(SITES+10):
            self.step(3,2 if i==0 else None)
        native,bank,charge=partition(self.key)
        self.assertEqual(int(bank.sum()),2*SITES)
        self.assertFalse(charge.any())
        self.assertTrue(((self.key>=0)&(self.key<=1)).all())

    def test_split_and_labels(self):
        a=set(z for _,_,xs in w.practice() for z in xs)
        b=set(z for _,_,xs in w.held() for z in xs)
        self.assertEqual((len(a),len(b)),(384,240))
        self.assertFalse(a&b or (a|b)&set(w.spellings()))
        role,size,names,lessons=next(w.course())
        x,y,z=w.packet(role,size,lessons)
        self.assertEqual(x.shape,y.shape)
        self.assertEqual(int((y>=0).sum()),6*w.STUDY)
        self.assertEqual(len(z),6*w.STUDY)
        self.assertEqual(len(set(z)),1)


if __name__=="__main__":
    unittest.main()
