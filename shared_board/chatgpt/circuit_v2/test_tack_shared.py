"""Ensure prefix reuse follows the complete prior body and omits later steps."""
from pathlib import Path
import sys, unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tack_shared as test
from townhall_cell import Single
from tack_shared import torch


def mock():
    clock=Single.__new__(Single)
    clock.net=torch.nn.Linear(2,1).eval().requires_grad_(False)
    clock.buf=torch.zeros(1,28357)
    clock.graph=None
    clock.current=torch.zeros(1,1,640)
    clock.v=torch.zeros(1,640)
    clock.x=torch.zeros(1,1,dtype=torch.long)
    clock.ticks=0
    def step():
        clock.v.fill_(2*clock.x.item())
        return torch.cat((clock.v[:,0:1].expand(-1,4096),clock.buf+clock.x.item()),1)
    clock.step=step
    return clock


class Replay(unittest.TestCase):
    @torch.no_grad()
    def test_identical_only(self):
        c=mock()
        first=c.buf.clone()
        second=first.clone()
        second[0,-1]=.25
        with test.common(c)as cost:
            r,s=c.advance([[1,2,3]],first)
            r.zero_()
            s.zero_()
            a,b=c.advance([[1,2,3]],second)
            self.assertEqual(b[0,-1],6.25)
            c.advance([[1,3,2]],first)
            self.assertEqual(cost["hits"],0)
            a,b=c.advance([[1,2,3]],first.clone())
            self.assertTrue((b==6).all()and(a==6).all())
            self.assertTrue(torch.equal(b,c.buf))
            self.assertEqual((c.x.item(),c.v[0,0].item(),c.ticks),(3,6.,12))
            self.assertEqual(cost,dict(calls=4,hits=1,steps=12,saved=3))
            c.x.fill_(4)
            self.assertEqual(c.one()[0,-1],10.)
        self.assertNotIn("advance",vars(c))
        with test.common(c)as another:
            c.advance([[1,2,3]],first)
            self.assertEqual(another["hits"],0)

    @torch.no_grad()
    def test_no_other_drives(self):
        c=mock()
        c.current.fill_(1)
        with self.assertRaises(AssertionError),test.common(c):
            c.advance([[1]],c.buf.clone())
        self.assertNotIn("advance",vars(c))
        with self.assertRaises(AssertionError),test.common(c):
            c.net.weight.add_(1)

    def test_no_trainer(self):
        with self.assertRaises(AssertionError),test.common(mock()):
            pass


if __name__=="__main__":
    unittest.main()
