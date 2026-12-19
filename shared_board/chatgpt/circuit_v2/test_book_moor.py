from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from book_cell import count,make
from book_moor import transplant
from fireside_run import serialize,restore,check_record
from keel_cases import DURATIONS,stamp,samples
from keel_audit import FROZEN


class TestMemoryCompetition(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(693)
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_initial(self):
        model=make("rail","small",False)
        x=torch.randint(8,4096,(2,261))
        x[:,:2]=torch.tensor([0,1])
        x[:,250:252]=torch.tensor([3,2])
        y,c=model(x)
        checks=[]
        for k in ("skiff","hull","moor"):
            net=make(k,"small",False)
            transplant(net,model)
            z,s=net(x)
            checks.append(count(net))
            self.assertTrue(torch.equal(y,z))
            self.assertEqual(check_record(c,s[:model.depth]),0)
            self.assertEqual(s[-1][0].size(1),226*(192 if k=="hull" else 64))
        self.assertEqual(len(set(checks)),1)

    @torch.no_grad()
    def test_scalar_reference(self):
        # Compare to an explicit list that is pruned after each contact.
        # Include negative strength, resets, exact ties, blocked values and
        # a common offset large enough to exceed the first binary bin.
        for kind in ("moor","skiff","hull"):
            net=make(kind,"small",False)
            k=net.slots
            on=torch.rand(3,350)>.22
            reset=torch.zeros_like(on)
            reset[1,130]=True
            on[1,130]=False
            live=torch.cat((torch.ones(3,k,dtype=torch.bool),on),1)
            raw=torch.randint(-4,5,(3,350+k)).float()/4
            raw[0].fill_(0.)
            take,ids,blank,potential=net.survive(raw,live,on,reset)
            for n in range(3):
                rows={i:int(raw[n,i]*1024) for i in range(k)}
                for i in range(350):
                    if reset[n,i]:
                        rows={}
                    if on[n,i]:
                        rows={j:q-32 for j,q in rows.items()}
                        rows[i+k]=int(raw[n,i+k]*1024)
                        if len(rows)>k:
                            if kind=="moor":
                                del rows[min(rows,key=lambda x:(rows[x],x))]
                            else:
                                del rows[min(rows)]
                    self.assertEqual(list(rows),take[n,i].nonzero().flatten().tolist())
                self.assertEqual(ids[n,~blank[n]].tolist(),list(rows))
                self.assertEqual((potential[n,~blank[n]]*1024).tolist(),list(rows.values()))

    @torch.no_grad()
    def test_chunk(self):
        x=torch.randint(8,4096,(2,155))
        x[:,:2]=torch.tensor([0,1])
        x[:,91:93]=torch.tensor([3,2])
        x[:,101:103]=torch.tensor([3,1])
        x[1,112:114]=torch.tensor([0,1])
        net=make("moor","small",False)
        for f in (net.spread,net.intensity,net.returning,net.couple):
            f.weight.normal_(0,.012)
        y,end=net(x)
        st=None
        parts=[]
        for j in range(x.shape[1]):
            z,st=net(x[:,j:j+1],st)
            parts.append(z)
            if j==91:
                bank=st[-1][0]
                copy=restore(serialize(st),net.initial(len(x)))
                self.assertEqual(check_record(st,copy),0)
                st=copy
            if j==101:
                self.assertTrue(torch.equal(bank,st[-1][0]))
        torch.testing.assert_close(y,torch.cat(parts,1),rtol=.0001,atol=.0001)
        self.assertLess(check_record(end,st),.0001)
        x[0,115:]=torch.randint(8,4096,x[0,115:].shape)
        a,_=net(x)
        self.assertTrue(torch.equal(y[:,:115],a[:,:115]))

    def test_learn(self):
        net=make("moor","small",False)
        x=torch.randint(8,4096,(3,123))
        x[:,:2]=torch.tensor([0,1])
        x[:,108:110]=torch.tensor([3,2])
        net.intensity.weight.data.normal_(0,.03)
        pred,_=net(x)
        pred[:,110:].float().square().mean().backward()
        for port in (net.importance,net.fan,net.probe,net.intensity):
            self.assertTrue(torch.isfinite(port.weight.grad).all())
            self.assertGreater(float(port.weight.grad.norm()),0)

    def test_pairs(self):
        self.assertEqual(stamp(),FROZEN)
        for delay in DURATIONS:
            deck=list(samples(delay))
            self.assertEqual(len(deck),64)
            for a,b in zip(deck[::2],deck[1::2],strict=True):
                self.assertEqual(a["target"],b["target"][::-1])
                self.assertEqual(a["prompt"][2:],b["prompt"][2:])
                self.assertEqual(a["questions"],b["questions"])
                self.assertNotIn(a["foil"],a["target"])


if __name__=="__main__":
    unittest.main()
