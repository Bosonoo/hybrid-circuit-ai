"""Permission from fresh sensory input and feedback from free simulation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import torch
from rest_hand import current
import contract as io
from rest_exposure import Card,Exposure,Delayed
import keyworld
import world


class Dummy:
    def initial(self,n):
        return torch.zeros(n,1)

    def tick(self,obs,st):
        n=len(st)
        y=io.Output(torch.tensor([[1.,0.,0.,0.,1.]]).repeat(n,1),
          torch.zeros(n,2),torch.zeros(n,5),torch.zeros(n,io.K+1),torch.zeros(n,4),torch.zeros(n,1))
        return y,st+1,None


class TestRest(unittest.TestCase):
    def test_fresh_or_moving(self):
        t=torch.rand(4,5,requires_grad=True)
        f=torch.tensor([False,True,False,True])
        d=torch.tensor([[0.,0.],[0.,0.],[0.,.1],[-1.,0.]])
        z=current(t,f,d)
        self.assertTrue(torch.equal(t[1:],z[1:]))
        self.assertTrue(torch.equal(t[:,:4],z[:,:4]))
        self.assertEqual(z[0,4].item(),0.)
        z.sum().backward()
        self.assertEqual(t.grad.sum().item(),19.)

    def test_owner_movement_recorded_before_cursor_lock(self):
        task=keyworld.make([bytes([0,0]),bytes([1,2])],223,"stale","cpu")
        deck=Exposure("cpu")
        deck.age=torch.tensor([.1,.18])
        for free in (False,True):
            net=Dummy()
            cur=keyworld.start(net,task)
            log=Card(net,deck,task,free)
            self.assertTrue(torch.equal(deck.observe(task,cur)[0].age,deck.age))
            row,_=log.run(task,cur,steps=1)
            self.assertEqual(row[:,:,4].sum().item(),2.)
            self.assertEqual(row.size(-1),14)
            self.assertEqual(bool(row[:,:,-1].sum()),free)
            self.assertEqual(torch.equal(log.state.body.cursor,cur.body.cursor),not free)

    def test_body_starts_again(self):
        test=world.make(335,[world.LATE]*3,"cpu",split="dev",theme=0)
        loop=Delayed(Dummy(),test)
        a,b=loop.run(16),loop.run(16)
        self.assertTrue(torch.equal(a,b))
        self.assertEqual(tuple(a.shape),(3,16,8))
        self.assertTrue((a[:,:,1]==0).all())
        self.assertTrue((a[:,0,4]==0).all())


if __name__=="__main__":
    unittest.main()
