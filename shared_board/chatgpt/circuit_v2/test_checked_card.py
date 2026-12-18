"""No stale, ambiguous or accidentally shared evidence in the classroom."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from checked_card import permitted
from checked_test import exchange,planned
from paper_window import Pad


class Tests(unittest.TestCase):
    def test_inhibition(self):
        known=torch.arange(95*8).float().reshape(1,95,8)
        bank=known.expand(6,-1,-1).clone()
        bank[2:]*=-1
        confidence=torch.tensor([1,0,1,1,1,1]).bool()[:,None]
        established=torch.tensor([0,1,0,1,1,0]).bool()[:,None]
        fresh=torch.tensor([1,1,1,1,0,0]).bool()
        ok=permitted(bank,known,torch.tensor([-1.,2.]),confidence,established,fresh)
        self.assertEqual(ok.shape,(6,1))
        self.assertEqual(ok[:,0].tolist(),[True,False,False,True,False,False])

    def test_partial_history(self):
        pad=Pad("cpu")
        old=pad.atlas.clone()
        for key,n in (("partial",26),("pair",2)):
            altered=exchange(pad,key)
            different=(altered.atlas!=old).flatten(2).any(-1)
            self.assertEqual(int(different.sum()),n)
            self.assertEqual(int(different[2].sum()),n)
            self.assertTrue(torch.equal(altered.layout,pad.layout))
        self.assertTrue(torch.equal(old,pad.atlas))
        self.assertTrue(set(planned(False))<=set(planned(True)))
        self.assertEqual(len(set(planned(True))),17)


if __name__=="__main__":
    unittest.main()
