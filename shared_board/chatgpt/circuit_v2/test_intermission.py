"""INTERMISSION. Check parity, direction, bounds and the causal exposure."""
from pathlib import Path
import sys, unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from intermission_cases import opposite, deck, ORIGINAL, MIXED, SWAPPED, ARMS
from intermission_cell import torch, Relay, scale, share, edge
from pilothouse_cell import offer
from treadle_cell import Advance


class Test(unittest.TestCase):
    def test_same_words(self):
        d = deck(1)
        for x, y in zip(MIXED, SWAPPED, strict=True):
            self.assertEqual(opposite(d[x]), d[y])
            self.assertNotEqual(d[x]["first"], d[y]["first"])
            self.assertEqual(d[x]["endpoint"], d[y]["endpoint"])
            self.assertEqual(d[x]["location"], d[y]["location"])
        for i in ORIGINAL:
            if i not in MIXED:
                with self.assertRaises(ValueError):
                    opposite(d[i])

    def test_share(self):
        torch.manual_seed(158589)
        q = torch.randn(40,4)
        q[0].zero_()
        sig = torch.zeros(40,15,32)
        answer = torch.randn(40,256)
        line = torch.rand(4,17)
        _,_,_,prior = offer(sig,torch.zeros(40,17),line,q,torch.ones(40),answer,"joint")
        v = share(q)
        self.assertTrue(torch.equal(prior, v))
        self.assertEqual(float(v[0]), 0.)
        self.assertTrue((v>=0).all() and (v<=1).all() and (v>0).any())
        self.assertTrue(torch.equal(scale(v,"coupled")+scale(v,"complement"), torch.ones_like(v)))
        self.assertFalse(bool(v[q.argmax(1)<2].count_nonzero()))

    def test_coupling(self):
        torch.manual_seed(1951)
        main = Advance("carry")
        old = torch.zeros(4,15)
        old[:, 0] = 1.
        x = torch.zeros(4,52)
        x[:,17] = 1.
        x[0,-1] = x[1,-1] = 1.
        q = torch.tensor([[0.,9.,0.,0.],[0.,0.,8.,0.],[0.,0.,4.,0.],[0.,0.,0.,3.]])
        expected = [edge.Link(main,k)(x,old) for k in ("normal","forward")]
        for j,k in enumerate(ARMS):
            b = Relay(main,k)
            with self.assertRaises(RuntimeError): b(x,old)
            b.receive(None,None,(q,None,None))
            z = b(x,old)
            if j < 2:
                self.assertTrue(all(torch.equal(a,r) for a,r in zip(z,expected[j])))
            for p in range(2,4):
                self.assertTrue(torch.equal(z[0][p],expected[0][0][p]))
            if k == "coupled":
                self.assertTrue(torch.equal(z[0][0],expected[0][0][0]))
                self.assertGreater(float(z[0][1,3].detach()), 22.)
            self.assertEqual(tuple(z[1].shape), (4,15))
            self.assertTrue(torch.equal(z[1],z[0].softmax(1)[:,2:]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
