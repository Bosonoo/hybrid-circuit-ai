import unittest
import torch
from codalength_run import move,decide
from wholeword_cell import signs


class ShiftTests(unittest.TestCase):
    def test_push_pull_and_no_leak(self):
        b=torch.arange(12.).view(1,-1,1)
        x=b.expand(-1,-1,16)
        a=b.clone()
        shifted,gate=move(x,b,1)
        self.assertEqual(gate.flatten().tolist(),[0,1,2,0,3,4,5,6,7,8,9,10])
        self.assertTrue(torch.equal(shifted[:,4:],x[:,3:11]))
        self.assertTrue(torch.equal(move(x,b,-1)[1][:,2:-1],b[:,3:]))
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(torch.equal(move(x,b,0)[0],x))

    def test_end_is_not_gold(self):
        table=signs()
        v=torch.zeros(1,12,16)
        self.assertEqual(decide(v,table)[1],0)
        v[0,4]=table[3]
        self.assertEqual(decide(v,table)[1],1)
        v[0,3]=table[3]
        self.assertEqual(decide(v,table)[1],0)

    def test_inner_slot_keeps_base(self):
        v=torch.full((1,12,16),7.)
        mix=torch.ones((1,12,1))
        u,w=move(v,mix,1)
        self.assertEqual((1+w*(u-1))[0,:,0].tolist(),[7,7,7,1,7,7,7,7,7,7,7,7])
