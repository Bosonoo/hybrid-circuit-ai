"""Test the decision with invented signals, including a restart in the middle of a turn."""
import unittest
import torch
from escrow_train import practice,equals
from escrow_cell import License,pack,latch
from escrow_cases import BATCH
from galley_run import replay


class TestGate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(172)
        self.table=torch.randn(130,102)
        self.gate=License()
        self.t=pack([[9,32,20,7,4,16,91,100],[9,32,20,7,4,16,95],[5,6]])

    def test_prefix(self):
        out,early=self.gate(self.table,self.t)
        self.assertEqual(early[0],early[1])
        self.assertNotEqual(out[0],out[1])
        self.assertEqual(out[2],early[2])

    def test_state(self):
        x=self.table[self.t]
        v=self.gate.charges(x)
        z=self.gate.charges(x[:,:4])[:,-1].detach()
        b=self.gate.charges(x[:,4:],replay(z))
        torch.testing.assert_close(v[:,4:],b,atol=2.e-6,rtol=0.)

    def test_latch(self):
        now=[(torch.randn(3,6),torch.randn(3,1)),
             (torch.randn(3,6144),torch.randn(3,1)),(torch.randn(3,6144),torch.randn(3,32))]
        before=[tuple(torch.randn_like(a) for a in part) for part in now]
        allow=torch.tensor([True,False,True])
        a,b,c=latch(before,now,2,allow)
        self.assertTrue(equals(a,now[0]))
        for part,z,y in zip((b,c),before[1:],now[1:]):
            self.assertTrue(torch.equal(part[0][allow],y[0][allow]))
            self.assertTrue(torch.equal(part[0][1],z[0][1]))
            self.assertTrue(torch.equal(part[1],y[1]))
        self.assertTrue(equals(tuple(now),latch(None,now,0,allow)))
        self.assertTrue(equals(tuple(now),latch(before,now,2,torch.ones_like(allow))))

    def test_repeat(self):
        data=[(torch.randint(8,130,(BATCH,6)),torch.arange(BATCH).remainder(2).float()) for _ in range(112)]
        g,y=practice(self.table,data,2)
        self.assertEqual(len(y),112)
        self.assertEqual(y[-1]["step"],112)
        self.assertTrue(0<y[-1]["loss"]<5)


if __name__=="__main__":
    unittest.main()
