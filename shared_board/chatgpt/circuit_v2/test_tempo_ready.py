"""Raw pulses count from the first observation, no examiner-supplied arming."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
import tempo as t
from tempo_ready import contact,Alert,Fit


class Alerts(unittest.TestCase):
    def test_cross(self):
        scores=torch.tensor([[[-1.,-1.],[1.,-1.],[-1.,0.],[-1.,1.],[-1.,-1.]]])
        armed=torch.ones_like(scores)
        armed[:,0]=0.
        initial=torch.zeros(1,2,dtype=torch.bool)
        a,old=contact(scores,armed,initial)
        self.assertEqual(a[0].int().tolist(),[[0,0],[0,1],[1,0],[0,0],[0,1]])
        b,last=contact(scores[:,:3],armed[:,:3],initial)
        d,other=contact(scores[:,3:],armed[:,3:],last)
        self.assertTrue(torch.equal(a,torch.cat((b,d),1)) and torch.equal(old,other))

    def test_zero(self):
        net=Alert(t.Bank("charge",1))
        x=torch.zeros(2,14,8)
        y,cmd,_=net(x)
        self.assertFalse(bool(cmd.any()))
        net.supervised=False
        base,unsuppressed,_=net(x)
        self.assertTrue(torch.equal(y,base))
        self.assertTrue(unsuppressed[:,0].all() and not unsuppressed[:,1:].any())

    def test_fit(self):
        clock=torch.randn(8,10,24,generator=torch.Generator().manual_seed(449))
        gold=clock[:,:,:2]>.1
        trial=Fit()
        trial.add(clock,gold)
        self.assertEqual(trial.weights().shape,(25,2))


if __name__=="__main__":
    unittest.main()
