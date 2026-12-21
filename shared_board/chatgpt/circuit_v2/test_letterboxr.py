"""Synthetic tests for the destination contact, without seeing task outcomes."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterboxr_cell as m
import letterboxr_cases as c


class Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(445)
        torch.set_num_threads(1)

    def test_contract(self):
        self.assertEqual(c.freeze(),c.freeze())
        self.assertEqual(len(set(c.lesson())),1466)
        a=m.Route("rc",1)
        b=m.Route("gru",1)
        self.assertTrue(torch.equal(a.signs,b.signs))
        self.assertFalse(torch.equal(a.signs,m.matrix(2)))
        for x in (a,b):
            self.assertLess(abs(sum(y.numel() for y in x.parameters())/12291-1),.01)

    def test_order(self):
        p=[47,49,51,13]
        q=[51,49,47,13]
        self.assertTrue(torch.equal(m.channels(p,"bag"),m.channels(q,"bag")))
        self.assertFalse(torch.equal(m.channels(p,"local"),m.channels(q,"local")))
        for kind in ("rc","gru"):
            model=m.Route(kind,1)
            self.assertFalse(torch.equal(*model(m.inputs([p,q])).unbind()))
            self.assertTrue(torch.allclose(*model(m.inputs([p,q],True)).unbind()))

    def test_hold(self):
        rows=[[25,33],[14,10,22,81],[11]]
        for kind in ("rc","gru"):
            model=m.Route(kind,1)
            ys=model(m.inputs(rows))
            retry=torch.cat([model(m.inputs([x])) for x in rows])
            self.assertTrue(torch.allclose(ys,retry,atol=2.e-6,rtol=1.e-5))
            ys.square().sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_native_update(self):
        r=m.Route("rc",1)
        ids=m.inputs([[21,23,35],[11,31]])
        y=torch.zeros(len(ids),52)
        for t in ids.T:
            gate,v=r.cell(torch.cat((r.signs[t],y),-1)).chunk(2,-1)
            new=y+(torch.tanh(v)-y)*torch.sigmoid(gate)
            y=torch.where(t.ne(0)[:,None],new,y)
        self.assertTrue(torch.allclose(r.pick(y),r(ids),atol=2e-6))

    def test_threshold(self):
        p,moves=m.decision(torch.tensor([[2.,2.,0.],[9.,0.,0.],[0.,9.,0.],[0.,0.,8.]]))
        self.assertEqual(moves.tolist(),[2,0,1,2])
        self.assertTrue(torch.allclose(p.sum(-1),torch.ones(4,dtype=p.dtype)))

    def test_ridge(self):
        t=[[8,9,10],[10,9,8],[44,42]]
        for kind in ("bag","local"):
            fit=m.solve(t,[0,1,2],kind)
            self.assertEqual(fit.numel(),12291)
            z=m.affine(t,fit,kind)
            if kind=="bag":
                self.assertTrue(torch.equal(z[0],z[1]))
            else:
                self.assertEqual(z.argmax(dim=1).tolist(),[0,1,2])


if __name__=="__main__":
    unittest.main()
