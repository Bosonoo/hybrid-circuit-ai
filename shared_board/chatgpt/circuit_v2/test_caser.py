import unittest
import torch
import fit_caser as cr
import contract as io
import assembly
import salute as s
from reconnect import Relink
from pack_eval import allowed_text


class TestRemix(unittest.TestCase):
    def test_physical_levels_match_proposal(self):
        g=torch.Generator().manual_seed(817)
        n=144
        z=lambda d:torch.zeros(n,d)
        logits=torch.randn(n,io.K+5,generator=g)*3.
        held=torch.randint(2,(n,io.K+4),generator=g).float()
        v,m=logits.split([io.K+1,4],1)
        y=io.Output(z(5),z(2),z(5),v.softmax(1),m.sigmoid(),z(65))
        body=io.Body(z(2),z(2),z(3),held,z(2))
        keys=io.propose(y,body).keys
        gold=(keys[:,:io.K].argmax(1)+1)*keys[:,:io.K].amax(1).long()
        miss,bad,_=cr.edges(logits,held,gold,keys[:,io.K:])
        self.assertFalse(miss.any())
        self.assertFalse(bad.any())

    def test_contact_preservation(self):
        start=dict(ok=True,key=20,shift=3,weak=7)
        rows=[start,dict(start,ok=False,shift=0),dict(start,shift=2),
              dict(start,shift=2,weak=6),dict(start,shift=2,weak=6)]
        self.assertEqual(cr.choose(rows),3)
        rows[0]["shift"]=0
        self.assertEqual(cr.choose(rows),0)
        k=torch.tensor([True,False])
        m=torch.zeros(2,4,dtype=torch.bool)
        base=k,m,k
        # Moving an error from one context to another is forbidden even
        # when the total number of erroneous practice cases stays constant.
        self.assertFalse(cr.rank((~k,m,k),base)["ok"])
        self.assertTrue(cr.rank((k&~k,m,k),base)["ok"])

    def test_saved_type_and_text_screen(self):
        self.assertIs(assembly.architecture("rehearse_caser"),Relink)
        self.assertIs(assembly.architecture("rehearse_greet"),s.Salute)
        self.assertTrue(allowed_text(b"deploy weights"))
        self.assertFalse(allowed_text(("ABC"+"@"+"xx"+"."+"invalid").encode()))
        self.assertFalse(allowed_text(("X"+":"+"/data").encode()))
        self.assertFalse(allowed_text((".".join(["10","0","0","1"])).encode()))
