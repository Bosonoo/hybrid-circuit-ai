"""Checks on the new training inputs and on the changed loss."""
from random import Random
import unittest

import torch
from book_course import excluded,question_key
from book_practice import contrasts,permission,two_facts,logic
from book_stream import train_cost,ANSWER,END,Edition,CODE


class TestCourse(unittest.TestCase):
    def test_request_exclusion(self):
        blocked,names=excluded()
        self.assertTrue(names.search("Arlo"))
        self.assertEqual(question_key([" Hello !"," Help.  "]),("hello","help"))
        r=Random(14714)
        for _ in range(48):
            group=dict(contrasts(r))
            self.assertEqual(len(group),5)
            name=group["write_name"][-1][1].rstrip(".")
            for task,v in group.items():
                self.assertIn(name,v[0][1])
                self.assertNotIn(question_key([v[0][1]]),blocked)
                if task in ("elicit","miniature"):
                    self.assertIn(name,v[1][1])
            p=dict(permission(r))
            self.assertEqual(p["permit"][:2],p["reject"][:2])
            self.assertNotEqual(p["permit"][2:],p["reject"][2:])
            a=dict(two_facts(r))
            self.assertEqual(a["edited"][:-2],a["other"][:-2])
            self.assertNotEqual(a["edited"][-1],a["other"][-1])
            self.assertTrue(logic(r)[1][-1][1])

    def test_answer_mask_is_loss_only(self):
        y=torch.tensor([[1,18,END,2,ANSWER+11,ANSWER+END,0]])
        h=torch.randn((1,7,32),requires_grad=True)
        reduced=train_cost(h,y,answers=True)
        reduced.backward()
        self.assertTrue(torch.equal((h.grad.abs().sum(-1)>0),((y&ANSWER)>0)))
        self.assertTrue(torch.isfinite(reduced))
        input_only=y&CODE
        h2=h.detach().clone().requires_grad_()
        empty=train_cost(h2,input_only,answers=True)
        empty.backward()
        self.assertEqual(empty.item(),0.)
        self.assertEqual(h2.grad.abs().sum().item(),0.)
        more=train_cost(h2,y)
        self.assertTrue(torch.allclose(more,train_cost(h2,input_only)))

    def test_early_and_assistant_only(self):
        corpus=torch.tensor([0,1,9,10,END,2,ANSWER+21,ANSWER+15,ANSWER+16,ANSWER+END])
        e=Edition.__new__(Edition)
        e.device="cpu"
        e.series=[(corpus,torch.tensor([[0]]))]
        y,early=e.brief_batch(1,5)
        h=torch.randn((1,5,32))
        stats=train_cost(h,y[:,1:],early,answers=True)
        gold=torch.nn.functional.cross_entropy(h.flatten(0,1),(y[:,1:]&CODE).flatten(),reduction="none")
        self.assertTrue(torch.allclose(stats,(gold*torch.tensor([2.,2.,2.,3.,0.])).sum()/9))
