import unittest
import torch

from ligature_cell import Ligature,exchange
from ligaturer_cell import Selective,CHOICES,gates
from test_ligature import Base,Codec


class TestChoice(unittest.TestCase):
    def setUp(self):
        self.actor=Selective(Base(),Codec())
        self.ids=torch.tensor([[0,1,8,v,12,3,1,9,3,2,9] for v in (10,11)])

    def test_full_agrees(self):
        y,t=self.actor(self.ids)
        old=Ligature(self.actor.body,Codec())
        old.mode="prefix"
        x,s=old(self.ids)
        self.assertTrue(torch.equal(y,x))
        self.assertTrue(torch.equal(t[-1][0],s[-1][0]))
        self.assertTrue(torch.equal(t[-1][1],s[-1][1]))
        self.assertTrue(torch.equal(t[-1][2][:,:1],s[-1][2]))

    def test_decision_only_at_end(self):
        seq=[0,1,8,10,12,3,1,9,3,2,9]
        denied={}
        for v in CHOICES:
            self.actor.choose(v)
            old=self.actor.silent(1)
            ignored=[]
            for j,k in enumerate(seq):
                sym=torch.tensor([k])
                _,_,skip=gates(self.actor.rule,old,sym,self.actor.join)
                _,new=self.actor.tick(sym,old)
                if skip.any():
                    self.assertTrue(torch.equal(old[0],new[0]))
                    ignored.append(j)
                old=new
            denied[v]=ignored
        self.assertEqual(denied["full"],[])
        self.assertEqual(denied["select"],[5,8])
        self.assertEqual(denied["lag"],[4,8])
        self.assertEqual(denied["never"],[4,5,8])
        self.assertEqual(denied["turned"],denied["select"])
        self.assertEqual(denied["select"],denied["swap"])

    def test_exchange_and_silence(self):
        self.actor.choose("select")
        _,start=self.actor(self.ids[:,:9])
        y,s=self.actor(self.ids[:,9:],start)
        x,w=self.actor(self.ids[:,9:],exchange(start))
        self.assertTrue(torch.equal(y[:,0],x[:,0]))
        self.assertEqual(y[:,1].argmax(-1).tolist(),[10,11])
        self.assertEqual(x[:,1].argmax(-1).tolist(),[11,10])
        self.assertTrue(torch.equal(s[-1][0],start[-1][0]))
        self.assertTrue(torch.equal(s[-1][2],w[-1][2]))
        _,zero=self.actor(torch.zeros(2,1,dtype=torch.long),s)
        self.assertTrue(all(not t.any() for t in zero[-1]))
