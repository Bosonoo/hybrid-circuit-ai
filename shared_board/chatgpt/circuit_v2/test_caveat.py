"""CAVEAT. Word order, numerical limits, update and no change to the reference writer."""
import unittest
from pathlib import Path
import torch

from caveat_fit import LOCK,order,build,pack,init,count
from caveat_cell import VERSIONS,apply,flow,owner
from ribbon_port import SheetAlphabet
from earmark_fit import codes
from caveat_cases import ALPHABET,panels


class Control(unittest.TestCase):
    def test_lock(self):
        p,q,old,digest=build()
        self.assertEqual(LOCK,digest)
        self.assertEqual((len(p),len(q),len(old)),(2048,1024,36))
        self.assertEqual(order(3).shape,(1024,32))
        self.assertTrue(torch.all(torch.bincount(order(1).flatten())==16))

    def test_limits(self):
        w=torch.Generator().manual_seed(347)
        base=torch.randn(500,4,generator=w).softmax(-1)
        level=torch.randn(500,generator=w)*5.
        new=apply(base,level)
        self.assertTrue(bool((new[:,[0,1,3]]<=base[:,[0,1,3]]).all()))
        self.assertTrue(torch.allclose(new.sum(-1),base.sum(-1)))
        self.assertTrue(torch.equal(base,apply(base,level*0.+100.)))
        self.assertTrue(bool((new[:,2]>=base[:,2]-1.e-7).all()))
        self.assertTrue(bool((apply(base,level*0.-100.)[:,2]==1.).all()))

    def test_contacts(self):
        from hashlib import sha256
        file=Path.home()/"Documents/data/hybrid-circuit-v2/v2books/edition1/alphabet.json"
        self.assertEqual(sha256(file.read_bytes()).hexdigest(),ALPHABET)
        port=SheetAlphabet(file)
        card=panels(True)[-32]
        x=pack(port,[card]).flatten(0,1)
        self.assertTrue(torch.equal(x[0],owner(port,codes(card["text"][0]))))
        self.assertEqual(sorted(x[0].tolist()),sorted(x[1].tolist()))
        for k in VERSIONS:
            p,_=init(k,1)
            self.assertEqual(count(p),10377 if k=="gru" else 10521)
            t=p(x)
            if k=="bag":
                self.assertEqual(float((t[0]-t[1]).abs().detach()),0.)
            else:
                self.assertNotEqual(float(t[0].detach()),float(t[1].detach()))
            self.assertTrue(torch.allclose(t,p(torch.nn.functional.pad(x,(0,0,0,4))),atol=1.e-6))
            t.sum().backward()
            self.assertGreater(float(p.look.weight.grad.norm()),0.)

    def test_prefix(self):
        a=torch.randn(2,7,16,generator=torch.Generator().manual_seed(42))
        valid=torch.ones(2,7,1,dtype=torch.bool)
        for k in range(1,7):
            old=flow(a,valid,False)[:,:k]
            changed=a.clone()
            changed[:,k:]*=-100.
            self.assertTrue(torch.equal(old,flow(changed,valid,False)[:,:k]))
            # The short vector may use a different floating point kernel.
            torch.testing.assert_close(old,flow(a[:,:k],valid[:,:k],False),rtol=0.,atol=2.e-7)


if __name__=="__main__":
    unittest.main()
