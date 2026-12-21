"""Local mathematical and state checks. No weights or data required."""
import unittest
import torch
from torch.nn import functional as F
from dilution_cell import shift,Measured
from wholeword_cell import pack,Region,FEATURE,ROWS,VALUE
from wordtrace_run import Tap


def portion(scores,mask,repeat=1):
    score=scores.masked_fill(~mask[...,None],-torch.inf)
    p=F.pad(score.repeat_interleave(repeat,dim=2),(0,0,1,0)).softmax(2)
    return p[:,:,1:].reshape(*scores.shape[:3],repeat,-1).sum(3),p[:,:,0]


class TestDilution(unittest.TestCase):
    def test_uniform(self):
        values=torch.full((3,1,56,32),-3.)
        mask=torch.arange(56)[None,None]<torch.tensor([0,4,56])[:,None,None]
        _,before=portion(values,mask)
        _,after=portion(shift(values,mask,4,True,1),mask)
        self.assertAlmostEqual(float(before[1,0,0]),.833925,places=4)
        self.assertAlmostEqual(float(before[2,0,0]),0.263986,places=4)
        self.assertTrue(torch.allclose(after[1],after[2]))
        self.assertTrue((after[0]==1).all())
        self.assertTrue(torch.isfinite(after).all())

    def test_duplicates_match_explicit_competitors(self):
        g=torch.Generator().manual_seed(7391)
        scores=torch.randn(5,3,8,32,generator=g,dtype=torch.float64)
        mask=torch.rand(5,3,8,generator=g)>.25
        mask[0]=False
        ref=9
        for n in [1,3,7]:
            for corrected in (False,True):
                expected=scores
                if corrected:
                    expected=expected-(mask.sum(2).clamp_min(1).double()*n/ref).log()[:,:,None,None]
                for a,b in zip(portion(shift(scores,mask,ref,corrected,n),mask),portion(expected,mask,n)):
                    torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)

    def test_hooks_and_permission(self):
        torch.manual_seed(1247)
        x=pack(torch.randn(15,FEATURE),torch.tensor([[4],[11]]))
        old=torch.randn(2,ROWS,VALUE).tanh()
        for style in ("local","protect"):
            body=Region(style)
            live=Tap(body).receive(x,old,"live")
            result={}
            for k in ("raw","scale","replica","invariant"):
                row=Measured(body,4,k,True).receive(x,old,"live")
                result[k]=row
                self.assertEqual(len(body.write._forward_hooks),0)
                self.assertEqual(len(body.permit._forward_hooks),0)
                self.assertTrue(torch.equal(row.address,live.address))
            for x1,y1 in ((live,result["raw"]),(result["invariant"],result["scale"])):
                self.assertTrue(all(torch.equal(x,y) for x,y in zip(x1,y1)))
            self.assertTrue(torch.equal(result["scale"].bank[0],live.bank[0]))
            self.assertTrue((result["scale"].keep[1]>live.keep[1]).all())
            self.assertTrue((result["replica"].keep<live.keep).all())


if __name__=="__main__":
    unittest.main()
