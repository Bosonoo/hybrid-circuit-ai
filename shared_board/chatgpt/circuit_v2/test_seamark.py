"""Tiny synthetic bank checks for the SEAMARK diagnostic."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seamark_probe import address,track,path,speech,torch,hit


class Signs(unittest.TestCase):
    @torch.inference_mode()
    def test_factors(self):
        keys=torch.eye(64)[:2].unsqueeze(0).repeat(2,1,1)
        x=torch.tensor([[0.,1.],[2.,-1.]])
        for mode,scale in (("soft",.5),("live",1.),("sharp",2.)):
            z=address(x,keys,mode)
            ratio=(scale*(x[:,1]-x[:,0])).exp()
            torch.testing.assert_close(z[:,1]/z[:,0],ratio)
            torch.testing.assert_close(z.norm(dim=1),torch.ones(2))
        assert torch.equal(address(x,keys,"live"),path.address(keys,x))
        assert torch.equal(address(x,keys,"peak"),keys[[0,1],[1,0]])
        assert not address(x,keys*0,"sharp").any()

    @torch.inference_mode()
    def test_chain(self):
        # Three nonzero arrows followed by a genuine gap. Mark each direct value.
        b=torch.zeros(2,64,256)
        for k in range(3):
            b[:,k,k+1]=1.
            b[:,k,64]=k+1.
        start=torch.eye(64)[[0,0]]
        tape,signal=speech.access(lambda x:x[:,:,2]-.5,b,start)
        self.assertFalse(tape.requires_grad)
        assert torch.equal(tape,path.chain(b,start))
        self.assertEqual(tape[0,:,64].tolist(),[1,2,3,0,0,0])
        for order,want in (([2,3],[1,3]),([3,2],[3,1]),([0,1],[0,0])):
            action=torch.eye(4)[order]
            depth,_=path.limits(action,tape,signal,"learn")
            self.assertEqual(depth.tolist(),want)
            self.assertEqual(path.select(tape,depth)[:,64].tolist(),want)
        # A later strong link cannot bridge an earlier lack of evidence.
        signal[:,1]=-1.
        self.assertEqual(path.limits(torch.eye(4)[[3,3]],tape,signal,"learn")[0].tolist(),[1,1])
        self.assertTrue(torch.equal(b[:,0],tape[:,0]))

    def test_grade(self):
        self.assertEqual(track([1,1,1]),0)
        self.assertEqual(track([0,1,0]),1)
        self.assertEqual(track([1,0,1]),2)
        self.assertFalse(hit(dict(gap=[1.,1.e-6])))
        self.assertTrue(hit(dict(gap=[2.e-6,1.])))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
