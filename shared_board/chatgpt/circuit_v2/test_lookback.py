"""Check the actual bank intervention and the strict source grade."""
from collections import namedtuple
from unittest import TestCase
import torch
from lookback_run import change,histories,SEAL,sig
from notepad_cell import DeskRegion,wrap,split
from lookback_scores import objective


class Voluntary(TestCase):
    def test_original_panel(self):
        d=histories()
        self.assertEqual(sig(d),SEAL)
        self.assertEqual([len(d[k]) for k in ("names","familiar")],[24,24])
        for k,values in d.items():
            for j,r in enumerate(values):
                self.assertEqual(r["field"],values[j^1]["field"])
                self.assertNotEqual(r["origin"],values[j^1]["origin"])
                self.assertNotIn(r["origin"],r["check"].split())

    def test_intervention(self):
        prior=DeskRegion().rest(1)
        v=prior._replace(bank=torch.full_like(prior.bank,.5),read=torch.ones_like(prior.read))
        page=namedtuple("Page","language held")(wrap((torch.ones(1),),v),False)
        cur=(10.,33.)
        after,where=change((page,cur))
        self.assertEqual(where,cur)
        self.assertEqual(after.held,page.held)
        parent,stored=split(after.language)
        self.assertTrue(torch.equal(parent[0],page.language[0]))
        self.assertTrue(torch.equal(stored.bank,torch.zeros_like(v.bank)))
        self.assertEqual(float(v.bank.mean()),.5)
        for x,y in zip(v[1:],stored[1:],strict=True):
            self.assertTrue(torch.equal(x,y))

    def test_is_it_the_page(self):
        r=dict(complete=1,opened=1,submitted=1,wrong=0,double=0,down=0,page_calls=1,
               light=1,view=1,visible="abc",initial=[0,0,0,1],buttons=[2,1],first=3,early=0)
        ev=dict(direct=dict(exact=0,mean=.99,least=.98,entropy=.01,stop=1),
            offered=dict(original=dict(exact=1,route=1)))
        obs=dict(normal=r,normal_twin=r,normal_empty=r)
        outputs=dict(normal="one",normal_twin="two",normal_empty="unknown")
        grade=lambda:objective(ev,obs,outputs,"normal","one","one","two")
        self.assertEqual(grade()["strict_repair"],1)
        outputs["normal_empty"]="one"
        self.assertEqual(grade()["strict_repair"],0)
        self.assertEqual(grade()["repair"],1)
        obs["normal_twin"]=dict(r,visible="different")
        with self.assertRaises(AssertionError):
            grade()
