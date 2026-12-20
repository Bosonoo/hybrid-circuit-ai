import unittest
import torch

from tableaur_train import captions,panels,decks,fit_loss,SETS
from tableaur_cell import Contact
from tableau_world import cast,VARIANTS
from parcel_route import Routed
from tableau_reader import Archive


class SharedReadTest(unittest.TestCase):
    def test_disjoint_named_casts(self):
        self.assertEqual(decks()["new"],"4321c04452421ce948d083a55e7272e8858f2992b715f711911155de7523274f")
        names=set()
        for deck in SETS:
            for d in panels(deck):
                self.assertTrue(names.isdisjoint(d["people"]))
                names.update(d["people"])
                self.assertEqual(len(set(d["shapes"])),3)
                if d["condition"]=="transfer":
                    self.assertEqual(set(d["shapes"][:2]),{6,7})
                    self.assertIn(d["shapes"][2],(0,1))
                for v in VARIANTS:
                    self.assertEqual(len(set(cast(d,v,r) for r in range(5))),5)
        self.assertEqual(len(names),240)

    def test_teaching_contrast(self):
        s=torch.eye(8)
        wrong=s.roll(1,dims=1)
        self.assertLess(float(fit_loss(s,"paired")),.01)
        self.assertGreater(float(fit_loss(wrong,"paired")),9.)
        self.assertAlmostEqual(float(fit_loss(s,"paired")),float(fit_loss(wrong,"rotated")),places=5)
        self.assertEqual(captions().shape,(8,14,10))

    def test_question_reads_only(self):
        text=captions()
        for form in ("PD4","GP4"):
            core=Routed(form).requires_grad_(False)
            initial=core.start(8)
            initial.bank.normal_()
            old=initial.bank.clone()
            rule=Contact()
            current,z=rule(text,core,initial)
            self.assertTrue(torch.equal(initial.bank,old))
            self.assertTrue(torch.equal(current.bank,old))
            self.assertEqual(tuple(z.shape),(8,3,26))
            self.assertTrue(torch.isfinite(z).all())
            z.mean().backward()
            self.assertIsNotNone(rule.offset.weight.grad)
            self.assertIsNotNone(rule.object.weight.grad)
            self.assertTrue(all(p.grad is None for p in core.parameters()))

    def test_only_identical_rasters_reuse_a_frame(self):
        import numpy as np
        a=Archive()
        v=np.zeros((450,800,3),np.uint8)
        self.assertEqual(a.put(v),0)
        self.assertEqual(a.put(v.copy()),0)
        v[18,55,2]=22
        self.assertEqual(a.put(v),1)


if __name__=="__main__":
    unittest.main()
