from collections import Counter
import unittest
from motiver_cases import lock,practice,partners,decks
from motiver_train import LOCK
from motiver_run import levels,act
from types import SimpleNamespace
from motive_cell import Goal,LIGHT
import torch


class OrderTest(unittest.TestCase):
    def test_grammar(self):
        data=decks()["opposed"]
        self.assertEqual(lock(),LOCK)
        for j,d in enumerate(data):
            other=data[partners(d)]
            self.assertEqual(partners(other),j)
            self.assertEqual(d["case"],other["case"])
            self.assertNotEqual(d["intent"],other["intent"])
            self.assertEqual(Counter(d["prompt"].lower().replace(",","").replace(".","").replace("?","").split()),
                Counter(other["prompt"].lower().replace(",","").replace(".","").replace("?","").split()))
        self.assertEqual(sum(1 for a in practice(2) if a["revised"]),768)

    def test_context(self):
        actor=SimpleNamespace(net=SimpleNamespace(goal=Goal()))
        x=torch.randn(1,8,LIGHT)
        seq=torch.cat([x,x.flip(1)])
        a,b=levels(actor,seq,torch.ones(2,8,dtype=torch.bool))
        self.assertTrue(torch.allclose(b[0],b[1],atol=2.e-6,rtol=0))
        self.assertEqual(act(torch.tensor([.60,.1,.10,.20])),2)
        self.assertEqual(act(torch.tensor([.04,.1,.10,.76])),3)
