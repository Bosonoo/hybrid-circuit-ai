import unittest

import torch

from loft_cases import SETTINGS,deck,lock,query,steps
from loft_cell import equip,latest
from loft_run import predecessors
from refrain_cell import Refrain
from daybook_cases import subjects
from galley_run import state_distance,replay


class ReadWidth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(47511)
        cls.base=Refrain("small",False,1).eval().requires_grad_(False)
        # Exercise nonzero address currents even at initialisation.
        cls.base.spread.weight.normal_(std=.04)
        cls.base.intensity.weight.normal_(std=.02)
        cls.m= equip(cls.base,"masked")
        cls.w= equip(cls.base,"full")
        cls.keys=torch.tensor([[0,1,*range(109,189),3,2,304,801,3,1,*range(400,418),3,2]])

    def test_pulses(self):
        active=torch.tensor([[[True,False,True,False,True],[True,True,True,False,False]]])
        self.assertEqual(latest(active,2).tolist(),[[[False,False,True,False,True],[False,True,True,False,False]]])
        self.assertTrue(torch.equal(active,latest(active,128)))

    def test_deck(self):
        self.assertEqual(list(subjects()),list(deck("familiar")))
        self.assertEqual(tuple(predecessors()),steps("short"))
        self.assertEqual(len(lock()),64)
        choices=set()
        for s in SETTINGS:
            for d in deck(s):
                choices.add(d["short"])
                for t in steps("short"):
                    self.assertLessEqual(len(query(d,"short",t)),72)
        self.assertEqual(len(choices),24)

    def test_size(self):
        def size(model):
            return sum(z.numel() for pair in model.initial(1) for z in pair)
        self.assertEqual(size(self.m),size(self.w))
        self.assertEqual(size(self.w)-size(self.base),18432)
        self.assertEqual(self.base.slots,32)
        for tree in (self.w,self.m):
            self.assertTrue(all(x is y for x,y in zip(tree.parameters(),self.base.parameters(),strict=True)))

    def test_matches(self):
        x,a=self.base(self.keys)
        y,b=self.m(self.keys)
        z,c=self.w(self.keys)
        self.assertLess(float((x-y).abs().max()),1e-4)
        self.assertTrue(torch.equal(x.argmax(-1),y.argmax(-1)))
        self.assertGreater(float((z-y).abs().max()),1e-4)
        self.assertTrue(torch.equal(a[-1][0],b[-1][0][:,-32*192:]))
        self.assertTrue(torch.equal(b[-1][0],c[-1][0]))
        self.assertFalse(bool(b[-1][0][:,:30*192].any()))
        expected=list(range(109,189))+list(range(400,418))
        self.assertTrue(torch.equal(b[-1][0].reshape(128,192)[30:,-96:],self.w.grid[expected]))

    def test_chunk(self):
        x,a=self.w(self.keys)
        v,s=self.w(self.keys[:,:75])
        backup=replay(s)
        y,b=self.w(self.keys[:,75:],backup)
        self.assertLess(float((x[:,75:]-y).abs().max()),.0001)
        self.assertLess(state_distance(a,b),.0001)
        self.assertEqual(state_distance(backup,s),0.)
        _,c=self.w(torch.tensor([[0,1,11,13,3,2]]),a)
        self.assertFalse(bool(c[-1][0][:,:126*192].any()))
        self.assertTrue(torch.equal(c[-1][0].reshape(128,192)[-2:,-96:],self.w.grid[[11,13]]))

    def test_ticks(self):
        state=None
        for x in self.keys.unbind(1):
            y,state=self.w(x[:,None],state)
        z,last=self.w(self.keys)
        self.assertLess(float((y[:,-1]-z[:,-1]).abs().max()),1e-4)
        self.assertLess(state_distance(last,state),1e-4)


if __name__=="__main__":
    unittest.main()
