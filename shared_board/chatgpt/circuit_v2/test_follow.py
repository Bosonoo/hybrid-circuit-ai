"""An end contact can compete only during an active character."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from torch import nn
from follow import FollowCore,VOCAB,GATES
from voice import WIDTH,LINKS,PLACES,SYMBOLS


class Tests(unittest.TestCase):
    @torch.no_grad()
    def test_continuation(self):
        # A tiny independent readout fixture, no release weights.
        core=FollowCore.__new__(FollowCore)
        nn.Module.__init__(core)
        core.eligible=nn.Linear(GATES,PLACES)
        core.eligible.weight.zero_()
        core.eligible.bias.fill_(.8)
        core.follow=nn.Linear(GATES,1)
        core.follow.weight.zero_()
        core.follow.weight[0,0]=1.
        core.follow.bias.zero_()
        core.projection=torch.zeros(PLACES,SYMBOLS,LINKS)
        core.offset=torch.zeros(PLACES,SYMBOLS)
        core.ports=torch.full((PLACES,SYMBOLS),2,dtype=torch.long)
        core.next_port=torch.tensor([19])
        prior=torch.zeros(4,WIDTH)
        prior[:,0]=torch.tensor([.1,.8,.9,.9])
        current,weight,signal=core.drive(prior,prior,torch.zeros(4,VOCAB),
                            torch.zeros(4,LINKS),torch.tensor([1,1,1,0]).bool())
        self.assertEqual(current.argmax(1).tolist(),[2,2,19,19])
        self.assertEqual(weight[:,0].tolist(),[1.,1.,1.,0.])
        self.assertEqual(signal.shape,(4,PLACES+1))


if __name__=="__main__":
    unittest.main()
