"""Verify optical support, study continuity and a capped print buffer."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import numpy as np
from types import SimpleNamespace
import mirror_visits
import mirror_window
import paper_window
import scriber
import type_study


class Support(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def evidence(self):
        g=torch.Generator().manual_seed(100199)
        known=.1+.9*torch.rand(2,95,8,generator=g)
        extra=.1+.9*torch.rand(1,95,8,generator=g)
        return known,extra

    def test_unsupported_and_ambiguous_are_inhibited(self):
        familiar,other=self.evidence()
        query=other[0,1:2]
        _,ok,_=scriber.support(query,familiar,other*0.)
        self.assertFalse(ok.item())
        exact=other.clone()
        exact[0,2]=query
        _,ok,_=scriber.support(query,familiar,exact)
        self.assertFalse(ok.item())
        value,ok,prior=scriber.support(query,familiar,other)
        self.assertTrue(ok.item())
        self.assertFalse(prior.item())
        self.assertEqual(int(value.argmax()),1)

    def test_no_conflict_if_same_key_in_both(self):
        familiar,other=self.evidence()
        query=familiar[1,18:19]
        other[0,18]=query
        votes,ok,old=scriber.support(query,familiar,other)
        self.assertTrue(ok.item())
        self.assertTrue(old.item())
        self.assertEqual(int(votes.argmax()),18)
        other[0,19]=query
        self.assertFalse(scriber.support(query,familiar,other)[1].item())

    def test_order_retained_in_two_sets_of_cards(self):
        pad=paper_window.Pad("cpu")
        lessons=type_study.content(pad,94317,2,"learn",100)
        a,b=type_study.sheets(lessons)
        self.assertNotEqual(a.copies.shape[1],95)
        self.assertEqual(a.copies.shape,b.copies.shape)
        deck=torch.cat((a.copies,b.copies[:,:31]),1)
        self.assertTrue(torch.equal(deck,lessons.copies))
        self.assertTrue((deck.sort(1).values==torch.arange(95)).all())
        self.assertEqual(len(set(tuple(x) for x in deck.tolist())),100)

    def test_no_signal_without_light_and_pairing(self):
        q=torch.ones((6,128))*.4
        self.assertFalse(scriber.brightness(q).any())
        familiar,other=self.evidence()
        current=other[0,1:3]
        self.assertFalse(scriber.support(current,familiar,other*0.)[1].any())

    def test_visible_storage_cap_cannot_hide_extra_edges(self):
        values=np.zeros((1,160,len(mirror_window.EVENTS)),dtype=np.float32)
        def fill(name,tick,x=1):
            values[0,tick,mirror_window.EVENTS.index(name)]=x
        fill("begin",0)
        for t in range(0,98,2):
            for name in ("raw","request","edge","delivered","applied","acted"):
                fill(name,t)
            fill("letter",t,65)
            fill("altered",t,65)
        fill("active",0)
        finish=SimpleNamespace(echo=torch.full((1,48),65,dtype=torch.long),position=torch.tensor([48]))
        pad=SimpleNamespace(charset=[""])
        event,=mirror_visits.measure(pad,"clean",0,torch.tensor(values),["a"*48],[""],finish,[0])
        self.assertTrue(event["exact"])
        self.assertEqual(event["chars"],49)
        self.assertEqual(event["overflow"],1)
        self.assertEqual(event["first"],"overflow")
        self.assertFalse(event["complete"])
        self.assertFalse(mirror_visits.tally([[event]]*3)["safe"])


if __name__=="__main__":
    unittest.main()
