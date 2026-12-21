"""Training-only contrast and recurrent state checks."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import portage_fit as fit


class Contrast(unittest.TestCase):
    def test_exact_slots(self):
        x=torch.zeros(3,4,10,requires_grad=True)
        rows=torch.tensor([0,2])
        pairs=torch.tensor([[0,1,2],[3,3,4]])
        cost=fit.paired(x,rows,pairs)
        self.assertAlmostEqual(float(cost.detach()),1.31326169,6)
        cost.backward()
        self.assertEqual(int(x.grad.ne(0).sum()),4)
        self.assertLess(x.grad[0,0,1].item(),0.)
        self.assertGreater(x.grad[0,0,2].item(),0.)
        self.assertLess(x.grad[2,3,3].item(),0.)
        self.assertGreater(x.grad[2,3,4].item(),0.)
    def test_speech_tags_hidden(self):
        length=fit.TICKS+1
        x=torch.full((fit.BATCH,length),9,dtype=torch.long)
        x[:,0]=0
        x[...,10:30]|=fit.deck.ANSWER|fit.deck.EDGE
        feed,target=fit.piece(x,1)
        self.assertTrue(torch.equal(feed,x[:,:-1]&4095))
        self.assertTrue(torch.equal(target,x[:,1:]))
    def test_controls(self):
        self.assertEqual(fit.SEAL,fit.lock())
        self.assertEqual(fit.FACTOR["ordinary"],0.)
        self.assertEqual(fit.FACTOR["paired"],.2)


if __name__=="__main__":
    unittest.main()
