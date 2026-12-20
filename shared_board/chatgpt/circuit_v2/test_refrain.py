"""Causal, scoring and neutral-extension tests for the new contact bank."""
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from refrain_cases import grade,mark,cases
from refrain_cell import Refrain,transplant
from book_cell import count
from book_rivet import Rivet
from book_train import setup


class Read(unittest.TestCase):
    def setUp(self):
        setup("cpu",31)
        self.words=torch.randint(8,4096,(3,72))
        self.words[:,0]=0
        self.words[:,1]=1
        self.words[:,43]=3
        self.words[:,44]=2
        self.words[1,30:33]=torch.tensor([0,1,21])
        self.words[2,55:57]=torch.tensor([0,1])
        self.prior=Rivet("small",False)
        self.net=Refrain("small",False,4)
        transplant(self.net,self.prior)

    @torch.no_grad()
    def open(self):
        self.net.intensity.weight.normal_(std=.025)
        self.net.spread.weight.normal_(std=.025)

    def test_freeze(self):
        self.assertEqual(mark(),"69221ccf5906035b37937f625ff106f44d20f9f253ffa61291f83efe6138db73")
        r=next(cases())
        kw=[r["obj"],"end",r["name"],"end"]
        s=" ".join([r["name"],r["obj"]]+["".join(chr(97+(j//k)%26) for k in (1,26,676))
                        for j in range(1201)]+[r["name"],r["obj"]])
        self.assertEqual(grade(r,"long",s,"end",*kw)["complete"],1)
        self.assertEqual(grade(r,"long",s,"limit",*kw)["ok"],0)
        self.assertEqual(grade(r,"long",s+" "+r["alt"],"end",*kw)["ok"],0)
        self.assertEqual(grade(r,"long",s,"end")["complete"],0)
        self.assertEqual(grade(r,"short",s,"end",*kw)["ok"],0)
        self.assertEqual(grade(r,"sum",r["total"],"end")["ok"],1)
        self.assertEqual(grade(r,"wait","Wait!","end")["ok"],1)

    def test_exact(self):
        direct,prev=self.prior(self.words)
        v,states=self.net(self.words)
        self.assertTrue(torch.equal(direct,v))
        self.assertEqual(count(self.net)-count(self.prior),290*self.net.d)
        self.assertTrue(all(torch.equal(x,y) for p,q in zip(prev,states[:-1],strict=True)
                            for x,y in zip(p,q,strict=True)))
        self.assertEqual(states[-1][0].shape,(3,6144))
        self.assertEqual(states[-1][1].shape,(3,32))
        self.assertEqual(self.net.grid[8:].unique(dim=0).shape[0],4088)
        v.mean().backward()
        for m in (self.net.spread,self.net.intensity):
            self.assertGreater(m.weight.grad.abs().sum().item(),0)
        self.open()
        self.net.silent=True
        self.assertTrue(torch.equal(direct,self.net(self.words)[0]))

    @torch.no_grad()
    def test_serial(self):
        self.open()
        for self.net.cycles in (1,4):
            full,states=self.net(self.words)
            pieces=[]
            step=None
            for k in self.words.split(1,1):
                v,step=self.net(k,step)
                pieces.append(v)
            torch.testing.assert_close(full,torch.cat(pieces,1),atol=3e-5,rtol=5e-5)
            for a,b in zip(states,step,strict=True):
                for x,y in zip(a,b,strict=True):
                    torch.testing.assert_close(x,y,atol=3e-5,rtol=5e-5)
            # The bank overwrites on owner input and holds on the reply.
            _,saved=self.net(self.words[:,:43])
            self.assertTrue(torch.equal(states[-1][0][0],saved[-1][0][0]))
            codes=states[-1][0].view(3,32,192)[:,:,-96:]
            self.assertTrue(torch.equal(codes[0],self.net.grid[self.words[0,11:43]]))
            self.assertEqual(int(codes[1].any(-1).sum()),11)
            self.assertEqual(int(codes[2].any(-1).sum()),15)

    def test_transfer(self):
        self.open()
        full,states=self.net(self.words)
        part,state=self.net(self.words[:,:35])
        changed=self.words.clone()
        changed[:,35:]=0
        alt,unused=self.net(changed)
        self.assertTrue(torch.equal(full[:,:35],alt[:,:35]))
        end,t=self.net(self.words[:,35:],state)
        torch.testing.assert_close(full,torch.cat((part,end),1),atol=2e-5,rtol=3.e-5)
        fresh,other=self.net(self.words[2:,55:])
        torch.testing.assert_close(fresh,full[2:,55:],atol=3.e-5,rtol=5.e-5)
        loss=end.square().mean()
        loss.backward()
        for m in (self.net.fan,self.net.probe):
            self.assertTrue(m.weight.grad.isfinite().all())
            self.assertGreater(m.weight.grad.abs().sum().item(),0.)


if __name__=="__main__":
    unittest.main()
