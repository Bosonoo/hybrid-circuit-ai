"""Synthetic checks, no access to any writer or practice answers."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyleafr_cell as g
import flyleafr_cases as c


class Gate(unittest.TestCase):
    def test_gate(self):
        np.testing.assert_array_equal(g.permission([.1,-1.,0.,.2,.1],[-1.,-1.,0.,.65,0.]),
                                      [True,False,False,False,True])

    def test_silence(self):
        m=g.Charge(g.fit([([9],1),([12],-1)],"ordered"))
        state=m.listen(g.initial(2),[[9],[12]])
        self.assertTrue(state[0]>0>=state[1])
        before=state.copy()
        for _ in range(4096):
            state=m.listen(state,[[],[]])
        np.testing.assert_array_equal(state,before)
        np.testing.assert_array_equal(m.listen(state,[[12],[12]]),before)

    def test_order(self):
        sample=[([9,17,22],1),([9,22,17],-1)]
        for mode in ("ordered","sorted","counts"):
            w=g.Charge(g.fit(sample,mode))
            a,b=w.listen(g.initial(2),[p for p,_ in sample])
            if mode=="ordered":
                self.assertTrue(a>0>b)
            else:
                self.assertAlmostEqual(a,b,places=10)

    def test_reproducible(self):
        x=[([7+j,9,15],1-2*(j%2)) for j in range(1,13)]
        self.assertEqual(g.fit(x,"shuffled"),g.fit(x,"shuffled"))
        self.assertNotEqual(g.fit(x,"shuffled")["active"],g.fit(x,"ordered")["active"])

    def test_course(self):
        self.assertEqual(c.seal(),"c95454f88f56c7f6d58c27c00150f0d554ad1c8aedde0ffdeb25267c3432993c")


if __name__=="__main__":
    unittest.main()
