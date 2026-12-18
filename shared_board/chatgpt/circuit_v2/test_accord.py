"""A matched amplitude need not imply a match on the other currents."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
import accord as a


class AccordTest(unittest.TestCase):
    def test_suppress_all_on_unfamiliar(self):
        data=torch.eye(a.K)
        label=torch.arange(a.K)
        v=data.clone()
        v[0,4]=.7
        for name in a.CHOICES:
            net=a.Support(name)
            net.reference.data.copy_(a.centres(data,label,name))
            expected=torch.full((a.K,),name!="shift",dtype=torch.bool)
            if name=="all":
                expected[0]=False
            self.assertTrue(torch.equal(expected,net.supported(v)))
            with torch.no_grad():
                net.weight.zero_()
                net.bias.copy_(v[0])
            seen=net(torch.ones(4,a.z.FEATURES))
            self.assertEqual(bool(seen.any()),name=="peak")

    def test_spread(self):
        item=torch.eye(a.K)
        target=torch.arange(a.K)
        sample=torch.cat((item,item*.85),0)
        spec=a.centres(sample,target.repeat(2),"all")
        net=a.Support("all")
        net.reference.data.copy_(spec)
        self.assertTrue(net.supported(sample).all())
        self.assertFalse(net.supported(item*.49).any())


if __name__=="__main__":
    unittest.main()
