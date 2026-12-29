"""Span losses can use practice labels and disappear completely for the live reader."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carillon_cases as cases
import carillon_cell as c
from test_treble import examples,Response
from carillon_cell import torch,Reader
from carillon_fit import STAMP


class Test(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(74139)
        self.obs=examples()
        self.source=Reader(Response(True),"source")
        self.role=torch.tensor(cases.labels(1,0,1))
        self.targets=torch.tensor(cases.paired(1,0,1))

    def test_audit(self):
        self.assertEqual(STAMP,tuple(cases.pin(cases.audit(i))for i in (1,2,3)))

    def test_parity_gradient(self):
        raw=self.source(self.obs)
        y=c.views(self.source,self.obs)
        self.assertTrue(torch.equal(y[:,0],raw[0]))
        for mode in cases.TRAIN:
            self.source.zero_grad()
            loss,_=c.lesson(y,self.role,self.targets,mode)
            loss.backward(retain_graph=True)
            for unit in (self.source.local,self.source.intent):
                self.assertGreater(float(unit.weight.grad.norm()),0.)
            self.assertTrue(all(torch.equal(a,b)for a,b in zip(raw,self.source(self.obs),strict=True)))

    def test_analytical(self):
        m=self.source
        with torch.no_grad():
            m.extra.uniform_(-.1,.1)
            scores=c.views(m,self.obs)
            x,_,ok=self.obs
            z=m.local(x).tanh()*ok[:,:,None]
            rank=m(self.obs)[1]
            index=c.spans(x,ok,"within")
            p=c.passage(x,ok,m.steps,m.style)
            a,b=z.chunk(2,2)
            left=torch.cat((p@a,p.transpose(1,2)@b),2)
            right=z.roll(c.H//2,2)
            for j in range(16):
                for k in (1,2):
                    live=(index[j]==k)&ok[j]
                    w=rank[j,live].softmax(0)
                    u,v=left[j,live],right[j,live]
                    # Use the independent pairwise form of covariance.
                    terms=(u[:,None]-u[None])*(v[:,None]-v[None])
                    covariance=.5*torch.einsum("i,j,ijh->h",w,w,terms)
                    truth=m.intent(torch.cat((w@z[j,live],4*covariance))).log_softmax(-1)
                    torch.testing.assert_close(scores[j,k,:2],truth[:2],rtol=2e-6,atol=2e-6)
                    torch.testing.assert_close(scores[j,k,2:].logsumexp(0),truth[2])

    def test_opposite(self):
        y=torch.zeros(16,3,4)
        y[:,:,2:]=-4
        y[:,0,:2]=torch.eye(2).repeat(8,1)
        y[:,1:,:2]=torch.eye(2)[self.targets]
        y=y.log_softmax(-1)
        a,v=c.lesson(y,self.role,self.targets,"both")
        self.assertEqual(list(v.values()),[16,16,16])
        b,_=c.lesson(y,self.role,self.targets,"double")
        torch.testing.assert_close(a,b)
        i=torch.arange(16)
        y[i,3-self.role]=y[i,3-self.role].flip(-1)
        d,v=c.lesson(y,self.role,self.targets,"both")
        e,_=c.lesson(y,self.role,self.targets,"lead")
        self.assertGreater(d,a)
        torch.testing.assert_close(e,a)
        self.assertEqual(v["private_other"],0)


if __name__=="__main__":
    unittest.main()
