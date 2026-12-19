"""Small adversarial tests for the direct text development assays."""
import unittest
from unittest.mock import patch

import torch

from book_cell import Rail, LinkedRail, SIZES
from book_reply import Reader
from book_request import cases
from request_scores import examine, list3
from book_scores import scores_for_slice


class TestCarry(unittest.TestCase):
    def setUp(self):
        state=torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state,state)
        torch.manual_seed(501)
        small=patch.dict(SIZES,{"tiny":(32,3)})
        small.start()
        self.addCleanup(small.stop)

    def test_zero_mixer_and_causal_gradient(self):
        circuit=Rail("tiny",False)
        torch.manual_seed(501)
        linked=LinkedRail("tiny",False,True)
        ids=torch.tensor([[0,1,533,3,2,91,89],[0,1,551,3,2,45,47]])
        y,_=circuit(ids)
        out,state=linked(ids)
        self.assertTrue(torch.equal(y,out))
        for _,_,field in state:
            self.assertLessEqual(float(field.detach().abs().max()),1.)
        out[:,-1,91].sum().backward()
        for bank in linked.fields:
            self.assertGreater(bank.pins.weight.grad.abs().max().item(),0.)
            self.assertEqual(bank.contacts.weight.grad.abs().max().item(),0.)
            with torch.no_grad():
                bank.pins.weight.normal_(0.,.03)
        linked.zero_grad()
        linked(ids)[0][:,-1,91].sum().backward()
        for bank in linked.fields:
            self.assertGreater(bank.contacts.weight.grad.abs().max().item(),0.)

    @torch.inference_mode()
    def test_branch_and_rest(self):
        model=LinkedRail("tiny",False)
        for field in model.fields:
            field.pins.weight.normal_(0.,.1)
        one=torch.tensor([[0,1,281,72,3,2]])
        _,s=model(one)
        saved=tuple(tuple(z.clone() for z in layer) for layer in s)
        branch,_=model(torch.tensor([[23,24,3]]),s)
        model(torch.tensor([[8,9,12,16]]),s)
        twin,_=model(torch.tensor([[23,24,3]]),s)
        self.assertTrue(torch.equal(branch,twin))
        for current,past in zip(s,saved):
            for t,u in zip(current,past):
                self.assertTrue(torch.equal(t,u))
        # A fresh document is the only text reset. A speaker change is not.
        reset,_=model(one,s)
        fresh,_=model(one)
        self.assertTrue(torch.equal(reset,fresh))
        self.assertFalse(torch.equal(model(one[:,1:],s)[0],model(one[:,1:])[0]))
        other=one.clone()
        other[:,-2:]=21
        self.assertTrue(torch.equal(model(other)[0][:,:-2],fresh[:,:-2]))

    @torch.inference_mode()
    def test_padding_does_not_clear_delayed_facts(self):
        reader=Reader.__new__(Reader)
        reader.device="cpu"
        reader.net=Rail("tiny",False).eval()
        _,both=reader.advance([[0,1,41,3,2],[0,1,51,9,3,2]])
        _,one=reader.advance([[0,1,41,3,2]])
        a,_=reader.advance([[1,8,3,2],[1,49,9,12,3,2]],both)
        b,_=reader.advance([[1,8,3,2]],one)
        torch.testing.assert_close(a[:1],b,rtol=1.e-4,atol=1.e-5)


class TestGrounding(unittest.TestCase):
    def test_requests(self):
        self.assertTrue(list3("1. A leaf\n2. A sock\n3. An orange"))
        self.assertTrue(list3("a hat, a map, and a snack"))
        self.assertFalse(list3("map, leaf, map."))
        self.assertFalse(list3("a hat"))
        ask=next(row for row in cases() if row[0]=="ask")
        def judge(s,end="end"):
            return examine(ask,[(end,[18])],lambda ids:s)[0]["passed"]
        self.assertTrue(judge("How old is "+ask[-1][0]+"?"))
        self.assertFalse(judge("How old is "+ask[-1][0]+"?","limit"))
        self.assertFalse(judge("Where is your puppy?"))
        self.assertFalse(judge("Where is Arlo? Who is Arlo?"))
        self.assertFalse(judge("Shall Arlo or Beni go?"))

    def test_arithmetic_rechecked(self):
        import math
        info=dict(correct=2,n=4,acc=.5,nll=.5*math.log(2),bytes=2,bpb=1.)
        panel={g:dict(all=info,answer=info) for g in ("chat","lessons","fiction")}
        row=scores_for_slice("trial",10,panel)
        self.assertEqual(row["chat_all_bpb"],1.)
        info["bpb"]=.9
        with self.assertRaises(AssertionError):
            scores_for_slice("trial",10,panel)
