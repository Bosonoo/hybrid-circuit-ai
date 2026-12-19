import unittest
import torch
import contract as io
from rest_keys import inhibit
from rest_keys_trial import strings


class Stale(unittest.TestCase):
    def test_output_and_release(self):
        body=io.rest(torch.zeros(3,2))
        keys=body.keys.clone()
        keys[:,4]=1.
        keys[:,io.K:]=1.
        body=body._replace(keys=keys)
        output=io.Output(torch.rand(3,5),torch.rand(3,2),torch.rand(3,5),
                         torch.ones(3,io.K+1),torch.ones(3,keys.shape[1]-io.K),torch.rand(3,100))
        fresh=torch.tensor([False,True,False])
        result=inhibit(output,fresh)
        for f,g in zip(output,result,strict=True):
            self.assertTrue(torch.equal(f[1],g[1]))
        for k in ("drives","gaze","pressure","text"):
            self.assertTrue(torch.equal(getattr(output,k),getattr(result,k)))
        self.assertTrue(io.propose(output,body).keys.bool().any())
        self.assertFalse(io.propose(result,body).keys[~fresh].bool().any())
        self.assertTrue((result.keys[~fresh,0]==1).all())

    def test_content_cannot_enable_stale(self):
        dark=torch.zeros(2,dtype=torch.bool)
        for n in range(5):
            r=io.Output(*[torch.rand(2,k) for k in (5,2,5,io.K+1,4,100)])
            a=inhibit(r,dark)
            self.assertEqual(a.keys[:,1:].count_nonzero().item(),0)
            self.assertEqual(a.modifiers.count_nonzero().item(),0)

    def test_split(self):
        a,b=strings()
        self.assertEqual(len(set(a+b)),2000)


if __name__=="__main__":
    unittest.main()
