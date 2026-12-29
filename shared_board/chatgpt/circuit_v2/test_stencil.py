"""Local controls for selection, interference and the negative control."""
from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stencil_fit as fit
from stencil_fit import torch,earlier,cases,pin,QUOTED


class Test(unittest.TestCase):
    def test_splits(self):
        for i in (1,2,3):
            s=cases.audit(i)
            self.assertEqual(pin(s),fit.data.STAMP[i-1])
            self.assertEqual(s["lessons"]["distinct"],2048)
            self.assertEqual(s["held"]["stencil"]["distinct"],2304)
            self.assertEqual(s["held"]["solo"]["distinct"],48)
            self.assertEqual(len(fit.schedule(i)),1024)

    def test_one_speaker(self):
        def quotes(x):return [s.rstrip(".,")for s in x.split('"')[1::2]]
        for group in cases.block("stencil",0):
            a,b,c,d=map(quotes,group)
            self.assertEqual(a,c[::-1])
            self.assertEqual(b,d[::-1])
            for s,t in zip(a,b,strict=True):
                self.assertNotEqual(s,t)
                self.assertEqual(sorted(cases.words(s)),sorted(cases.words(t)))
            for s in group:self.assertEqual(sorted(cases.words(s)),sorted(cases.words(group[0])))
        for k in range(128):
            batch=cases.batch(1,k)
            for t in range(8):
                fixed=quotes(batch[t][0])
                other=quotes(batch[t+8][0])
                swap=quotes(batch[(t^1)+8][0])
                self.assertEqual(sum(s==u for s,u in zip(fixed,other)),1)
                self.assertEqual([s==u for s,u in zip(fixed,other)],[s!=u for s,u in zip(fixed,swap)])
                self.assertEqual(batch[t][1],batch[t+8][1])
                self.assertNotEqual(batch[t][1],batch[(t^1)+8][1])

    def test_splice(self):
        for width in (7,13):
            v=torch.ones(32,10,dtype=torch.bool)
            old=torch.randn(32,10,136)
            y=torch.arange(32)%2
            new=torch.randn(16,width,136)
            mask=torch.ones(16,width,dtype=torch.bool)
            (q,_,m),z=fit.splice(((old,None,v),y),(new,mask))
            at=list(QUOTED)
            keep=[j for j in range(32)if j not in at]
            self.assertTrue(torch.equal(z,y) and torch.equal(old[keep],q[keep,:10]))
            self.assertTrue(torch.equal(new,q[at,:width]))
            self.assertFalse(m[keep,10:].any() or m[at,width:].any())

    def test_shuffle(self):
        logits=torch.zeros(32,4)
        logits[list(QUOTED),0]=torch.arange(8).repeat(2).float()
        self.assertEqual(float(earlier.signed(logits,"equal")),0.)
        self.assertGreater(float(earlier.signed(logits,"shift")),0.)
        logits.requires_grad_(True)
        earlier.signed(logits,"shift").backward()
        self.assertTrue(logits.grad.isfinite().all() and logits.grad.any())
        self.assertFalse(logits.grad[[j for j in range(32)if j not in QUOTED]].any())


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
