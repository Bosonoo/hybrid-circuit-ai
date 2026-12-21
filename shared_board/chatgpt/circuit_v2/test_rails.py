"""Rail endpoints, nearly held voltages, recurrent bias and native polarity."""
import unittest
import numpy as np
from rails_cell import electrical,reduced,rails,inputs,advance,command,size


class TestBridge(unittest.TestCase):
    def test_endpoints(self):
        previous=np.array([.5,-.2,1.,-1.,.75],dtype=np.float32)
        gate=np.array([0,1,.5,1e-14,1.-1e-7],dtype=np.float32)
        target=np.array([-.5,.5,-1.,.9,1.],dtype=np.float32)
        np.testing.assert_array_equal(electrical(previous,gate,target),previous*gate+(1.-gate)*target)
        with self.assertRaises(AssertionError):
            electrical(previous,gate-1.,target)

    def test_random(self):
        rng=np.random.default_rng(17238)
        def noise(*dims):
            return rng.normal(0,.65,dims).astype(np.float32)
        p={"cell.weight_ih":noise(48,15),"cell.weight_hh":noise(48,16),
           "cell.bias_ih":noise(48),"cell.bias_hh":noise(48),"out.weight":noise(3,16),
           "out.bias":noise(3)}
        x=noise(256,15)
        v=np.tanh(noise(256,16))
        mean=np.linspace(.01,.99,16,dtype=np.float32)
        raw,hold,n,c=inputs(p,x,v)
        alt=hold*v+(1-hold)*np.tanh(n+c*mean)
        folded=reduced(p,mean)
        self.assertEqual(size(p),1635)
        self.assertEqual(size(folded),1075)
        for a,b in zip(advance(p,"gru",x,v),rails(p,x,v)):
            np.testing.assert_allclose(a,b,atol=1e-6,rtol=1e-6)
        for a,b in zip(advance(folded,"rc",x,v),(command(p,alt),alt)):
            np.testing.assert_allclose(a,b,atol=5e-6,rtol=5e-6)
        self.assertGreater(np.max(abs(alt-advance(p,"gru",x,v)[1])),.1)


if __name__=="__main__":
    unittest.main()
