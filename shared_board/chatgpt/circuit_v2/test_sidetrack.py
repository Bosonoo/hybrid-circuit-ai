from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sidetrack_cases import partner
from sidetrack_cell import adjust,Persist
from notepad_cell import Memory
from ownvoice_run import same


def state(index=0):
    m=Memory(torch.zeros(1,2),torch.zeros(1,12,16),torch.zeros(1),
            torch.tensor([index]),torch.ones(1,96))
    return ((torch.zeros(1),),tuple(m)+(torch.arange(8)[None].float(),))


class Fake(torch.nn.Module):
    def field(self,a,b):
        return b[:,0,None,None].expand(-1,12,16)

    def scan(self,raw,h,page):
        return torch.ones(4)/4,state(0)

    def forward(self,ids,h):
        return torch.ones(1),state(1)


class Carry(unittest.TestCase):
    def test_matching(self):
        for j in range(32):
            q=partner(j)
            self.assertEqual(partner(q),j)
            self.assertNotEqual(q,j)
            self.assertEqual((q+q//8)%4,(j+j//8)%4)

    def test_message(self):
        s=state()
        m=(torch.ones(1,8),torch.ones(1,1))
        active=adjust(Fake(),s,s,m,False)
        self.assertTrue(active[-1][1].eq(1).all())
        self.assertFalse(s[-1][1].any())
        for result in (adjust(Fake(),s,s,m,False,True),adjust(Fake(),s,s,m,True),
                      adjust(Fake(),state(1),s,m,False),adjust(Fake(),None,s,m,False)):
            self.assertTrue(same(result,s))

    def test_write_and_empty(self):
        a=Persist(Fake(),None)
        _,z=a.scan(None,None,False)
        self.assertFalse(z[-1][1].any())
        _,w=a(torch.tensor([[3]]),z)
        self.assertTrue(torch.equal(w[-1][0],w[-2][-1]))
        self.assertTrue(w[-1][1].item())
        _,after=a.scan(None,w,False)
        _,late=a.scan(None,after,False)
        self.assertTrue(same(late[-1:],w[-1:]))
        self.assertEqual(sum(x.numel() for x in w[-1]),9)


if __name__=="__main__":
    unittest.main()
