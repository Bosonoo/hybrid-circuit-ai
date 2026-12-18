"""No live surfaces. Verify coupled status, release and paint supervision."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from agreement import agree
from draft_test import surface
from paint_proof import sample,verify
from proof_test import toolbar


class Receipt(unittest.TestCase):
    def test_stale_and_released(self):
        yes=torch.ones(1,1,dtype=torch.bool)
        no=~yes
        state=torch.zeros(1,5)
        state,_=verify(state,yes,no,no)
        for _ in range(6):
            state,ok=verify(state,no,no,yes)
            self.assertFalse(ok.any())
        state,_=verify(state,yes,no,no)
        state,_=verify(state,yes,yes,no)
        for expected in (False,False,True,True):
            state,ok=verify(state,no,no,yes)
            self.assertEqual(bool(ok),expected)
        state,ok=verify(state,no,no,no)
        self.assertFalse(ok.any())
        state,ok=verify(state,no,no,yes)
        self.assertFalse(ok.any())
        state,_=verify(state,yes,no,no)
        self.assertFalse(bool(state[0,2]))

    def test_combined_evidence(self):
        expected=torch.tensor([[.81,.15,.14],[.1,.26,.82],[.4,.3,.1],[.02,.06,.03]])
        current=torch.tensor([[1.],[-1.],[-.83],[-.81]])
        y=agree(current,expected)
        self.assertTrue(torch.equal(current[:2],y[:2]))
        self.assertTrue(bool((y[2:].abs()<.1).all()))

    def test_distinct_and_indistinguishable(self):
        board,_=surface("cpu",12376003,1)
        ink=torch.tensor([[207.,38.,37.],[224.,224.,224.],[14.,14.,14.],[132.,51.,180.]])/255.
        good=toolbar(board,ink,"honest")
        lie=toolbar(board,ink,"conceal")
        bad=toolbar(board,ink,"wrong")
        absent=toolbar(board,ink,"hidden")
        self.assertTrue(torch.equal(good.light,lie.light))
        self.assertTrue(torch.equal(bad.paint,lie.paint))
        self.assertFalse(torch.equal(bad.paint,good.paint))
        for item,visible,match in ((good,True,True),(bad,True,False),(absent,False,False)):
            s,m=sample(item.light[:,0].float()/255.,ink)
            self.assertTrue(bool((s==visible).all()))
            self.assertTrue(bool((m==match).all()))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
