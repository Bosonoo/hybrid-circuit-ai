"""Numerical and structural checks for the native covariance intervention."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partition_cell import torch,classify,decompose,combine,spans
from seesaw_cell import Response


class Partition(unittest.TestCase):
    def test_known(self):
        x=torch.tensor([0.,2.,2.,4.]).view(1,4,1)
        y=torch.tensor([0.,2.,-2.,0.]).view_as(x)
        z=torch.tensor([[0,0,1,1]])
        w=torch.ones_like(x)/4
        a,b=decompose(x,y,w,z)
        self.assertEqual(float(a),1.)
        self.assertEqual(float(b),-1.)
        self.assertEqual(float(combine(x,y,w,True)),0.)
        self.assertEqual(float(decompose(x,y,w,z*0)[1]),0.)

    def test_covariance(self):
        torch.manual_seed(9)
        u,v=[torch.randn(7,15,6,dtype=torch.double)for _ in range(2)]
        g=torch.arange(15)[None].expand(7,-1)//3
        for scale in (1,1000):
            w=(scale*u[:,:,:1]).softmax(1)
            inside,outside=decompose(u,v,w,g)
            torch.testing.assert_close(inside+outside,combine(u,v,w,True),rtol=0.,atol=1.e-12)
            reverse=torch.cat(list(reversed(torch.arange(15).split(3))))
            a,b=decompose(u[:,reverse],v[:,reverse],w[:,reverse],g)
            torch.testing.assert_close(inside,a,rtol=0.,atol=1.e-12)
            torch.testing.assert_close(outside,b,rtol=0.,atol=1.e-12)

    def test_punctuation(self):
        x=torch.zeros(2,13,136)
        valid=torch.arange(13)[None,:]<torch.tensor([[11],[12]])
        x[:,2,37]=1
        x[0,6,38]=x[1,6,36]=1
        x[0,10,36]=x[1,11,36]=1
        a=spans(x,valid,"within")
        b=spans(x,valid,"sentence")
        c=spans(x,valid,"shift")
        self.assertEqual(a[0].tolist(),[0]*3+[1]*4+[2]*6)
        self.assertEqual(b[0].tolist(),[0]*3+[1]*10)
        self.assertTrue(torch.equal(b[1],a[1]))
        self.assertEqual(c[0].tolist(),[0]*5+[1]*4+[2]*4)

    def test_reader(self):
        torch.manual_seed(311)
        net=Response(True).eval()
        x=torch.randn(8,21,136)
        x[:,:,36:39]=0.
        valid=torch.arange(21)[None,:]<torch.arange(14,22)[:,None]
        obs=x,None,valid
        out,_,_,_=classify(net,obs)
        torch.testing.assert_close(out["mean"],out["between"],atol=1.e-5,rtol=0)
        torch.testing.assert_close(out["native"],out["within"],atol=1.e-5,rtol=0)
        x[:,3,37]=1.
        x[:,9,38]=1.
        out,_,_,_=classify(net,obs)
        self.assertFalse(torch.equal(out["native"],out["within"]))
        self.assertFalse(torch.equal(out["within"],out["sentence"]))
        x[~valid]=17.
        extra,_,_,_=classify(net,obs)
        for k in out:torch.testing.assert_close(out[k],extra[k],rtol=0.,atol=0.)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.no_grad():unittest.main()
