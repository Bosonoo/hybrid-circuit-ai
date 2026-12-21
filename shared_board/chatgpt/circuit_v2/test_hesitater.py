import unittest
import torch
from hesitater_cell import Level,Scale,loss_for
from hesitate_cell import Signal,Compass,WIDTH,METER
from hesitater_cases import prepare,screen,earlier,COUNT
from hesitater_fit import LOCK,fresh,tick


class Study(unittest.TestCase):
    def test_separation(self):
        train,sets,k=prepare()
        self.assertEqual(k,LOCK)
        self.assertEqual(len(train),COUNT)
        self.assertEqual(len(sets["fresh"]),24)
        self.assertEqual(screen("earlier",4),earlier.screen(4))
        self.assertNotEqual(screen("fresh",4),earlier.screen(4))

    def test_exact_scale(self):
        torch.manual_seed(123)
        parent=Compass().requires_grad_(False)
        parent.scope[-1].bias.fill_(1.)
        inp=Signal(torch.randn(30,4).softmax(-1),torch.randn(30,WIDTH),torch.rand(30,METER))
        old,p,q=parent(inp)
        m,o=fresh()
        combined=Scale(parent,m)
        self.assertEqual(m.adjust.numel(),4)
        self.assertTrue(torch.equal(old,combined(inp)[0]))
        labels=torch.tensor([0,1,-1]*10)
        packet=(inp.menu,p,q,labels,torch.tensor([[0,1],[3,4],[6,7]]))
        for j in range(1,9):
            self.assertGreater(tick(m,o,packet,j)["size"],0.)
        y,newp,newq=combined(inp)
        self.assertTrue(torch.allclose(y.sum(1),torch.ones(len(y))))
        self.assertTrue(torch.equal(old[:,::2],y[:,::2]))
        self.assertTrue(torch.equal(p[0].expand_as(newp)==p,newp[0].expand_as(newp)==newp))
        self.assertTrue(torch.equal(q.argsort(),newq.argsort()))
        self.assertFalse(torch.equal(y,old))
        self.assertTrue(all(t.grad is None for t in parent.parameters()))


if __name__=="__main__":
    unittest.main()
