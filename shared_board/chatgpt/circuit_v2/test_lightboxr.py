from pathlib import Path
import os
import unittest
import torch
import numpy as np
import lightboxr_fit as fit
import lightboxr_run as trial
import lightbox_run as first


class Practice(unittest.TestCase):
    root=Path(os.environ["CIRCUIT_V2_HOME"])

    def test_same_exposure(self):
        old=fit.first.inputs(self.root)
        bank=fit.inputs(self.root)
        self.assertEqual(tuple(bank.shape),(74,95,16,8))
        self.assertTrue(torch.equal(bank[:2],old[:2]))
        self.assertTrue(torch.equal(bank[2::2],old[2::2]))
        self.assertTrue(torch.equal(bank[3:27:2],bank[27:51:2]))
        self.assertTrue(torch.equal(bank[3:27:2],bank[51::2]))
        self.assertTrue((old[3::2]!=bank[3::2]).flatten(1).any(1).all())
        for i in (1,2,3):
            a,b=[torch.Generator().manual_seed(fit.SEED+500+i) for j in (1,2)]
            for k in range(3):
                x,y=fit.batch(old,a)
                q,j=fit.batch(bank,b)
                self.assertTrue(torch.equal(y,j))
                self.assertTrue(torch.equal(a.get_state(),b.get_state()))
                self.assertTrue(10<(x!=q).any(1).sum()<100)

    def test_pair(self):
        x=trial.images(self.root)
        self.assertTrue(np.array_equal(x[:8],first.images(self.root)))
        self.assertEqual(x.shape,(10,95,16,8))
        for j in (8,9):
            self.assertEqual(len(np.unique(x[j],axis=0)),95)
        for k in first.SCENES:
            self.assertEqual(trial.sign(trial.cases(k)),first.sign(first.cases(k)))
        self.assertEqual(len(trial.cases("another")),48)
        for x,y in zip(trial.cases("another"),trial.cases("font"),strict=True):
            self.assertEqual(x["face"],y["face"]+6)
            self.assertEqual(trial.sign(dict(x,face=y["face"])),trial.sign(y))

    def test_fit(self):
        bank=fit.inputs(self.root)
        for mode in fit.WIRES:
            n,opt=fit.new(1,mode)
            x,y=fit.batch(bank,torch.Generator().manual_seed(1))
            s=torch.nn.functional.cross_entropy(n(x),y)
            s.backward()
            self.assertTrue(all(p.grad.norm()>0 for p in n.parameters()))
            self.assertEqual(fit.config(1,mode)["count"],fit.first.config(1,mode)["count"])
