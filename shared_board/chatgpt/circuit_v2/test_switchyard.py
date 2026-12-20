"""SWITCHYARD. Comparison arms, tap losses, split and causal contrasts."""
import unittest
import torch
import re
import caravan_train
from switchyard_train import LOCK,new,order,count
from switchyard_cases import case,audit,sign,NEW,base
from switchyard_cell import address,METHODS,WIDTH
from caravan_cell import LIGHT


class Wiring(unittest.TestCase):
    def test_matched_words(self):
        self.assertEqual(sign(audit()),LOCK)
        for x,y in zip(*map(case,NEW),strict=True):
            objects=lambda r:[s for s in re.findall("[a-z]+",r["prompt"]) if s in base.PLACES]
            self.assertEqual(objects(x),objects(y))
            self.assertEqual(x["order"],y["order"][::-1])
            self.assertEqual(x["intent"],y["intent"])

    def test_slots_are_distinct_from_features(self):
        q=torch.arange(3.).view(1,3,1).expand(1,3,WIDTH)
        eye=torch.eye(3).unsqueeze(0)
        for style in METHODS:
            self.assertTrue(torch.equal(q,address(q,eye,style)))
        switch=eye.flip(1)
        self.assertTrue(torch.equal(q.flip(1),address(q,switch,"across")))
        self.assertTrue(torch.equal(q,address(q,switch,"local")))

    def test_initial_state_and_first_five_rows_unchanged(self):
        for i in (1,2,3):
            former=caravan_train.new(i)
            revised=new(i)
            self.assertEqual(count(revised)-count(former),10*(WIDTH+1))
            x=torch.randn(3,18,LIGHT)
            m=torch.rand(3,18)>.4
            q=revised.receive(x,m)
            h=former.receive(x,m,"serial")
            self.assertTrue(torch.equal(q[:,:5],h))
            for method in METHODS:
                a,_=revised.resolve(q,method,True)
                for v,w in zip(a,former(x,m,"serial"),strict=True):
                    self.assertTrue(torch.equal(v,w))

    def test_no_gradients_across_labels_or_padding(self):
        for method in METHODS:
            model=new(1)
            x=torch.randn(3,25,LIGHT,requires_grad=True)
            mask=torch.rand(3,25)>.4
            u,v,w=model(x,mask,method)
            (u.sum()+v.sum()+w.sum()).backward()
            self.assertGreater(model.links.weight.grad.abs().max(),0)
            self.assertGreater(model.trace.weight.grad.abs().max(),0)
            self.assertEqual(x.grad[~mask].abs().max(),0)

    def test_pause_resume_with_saved_tensors(self):
        x=torch.randn(1,18,LIGHT)
        m=torch.rand(1,18)>.2
        for i in (1,2,3):
            net=new(i)
            z=net.receive(x,m)
            q=net.receive(x[:,:9],m[:,:9])
            full=net.receive(x[:,9:],m[:,9:],q.clone())
            self.assertTrue(torch.allclose(z,full,atol=2e-6,rtol=1.e-5))
            for method in METHODS:
                for a,b in zip(net.resolve(z,method)[0],net.resolve(full,method)[0],strict=True):
                    self.assertTrue(torch.equal(a.argmax(-1),b.argmax(-1)))
