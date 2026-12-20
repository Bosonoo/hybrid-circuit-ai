"""CROSSWIRE. Synthetic switches, receipt checks and cleanup tests only."""
import unittest
import torch
from crosswire_cell import PUT,intervene,held,donor,flip
from crosswire_cases import labels
from crosswire_run import movement
from refrain_cell import Refrain


class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(37537)
        cls.net=Refrain("small",False,1).eval()
        cls.start=torch.tensor([[0,1,19,11,3],[0,1,18,11,3]])
        cls.prompt=torch.tensor([[1,12,13,3,2]]*2)
        with torch.no_grad():
            _,cls.s=cls.net(cls.start)

    def test_count(self):
        self.assertEqual([len(labels(k)) for k in range(3)],[14,32,100])

    @torch.no_grad()
    def test_state_continues(self):
        for policy in PUT:
            with intervene(self.net,2,policy):
                head,z=self.net(self.prompt,self.s)
                held(self.s,z,2,policy)
                a,b,c=movement(self.s,z,2)
                self.assertEqual(a==0,policy in ("freeze_r","freeze_rp"))
                self.assertEqual(b==0,policy in ("freeze_p","freeze_rp"))
                self.assertGreater(c,0)
                self.assertTrue(torch.isfinite(head).all())
                self.assertFalse(z[-2][1].any())
                self.assertFalse(z[-1][1].any())

    @torch.no_grad()
    def test_no_accidental_silence(self):
        for p in PUT:
            with intervene(self.net,2,p):
                _,state=self.net(torch.tensor([[1,18],[1,19]]),self.s)
                self.assertTrue(state[-2][1].all())
                self.assertTrue(state[-1][1].abs().sum() > 0)

    def test_separate_stored_fields(self):
        for k in ("give_keys","give_values","give_panel","give_all","give_r"):
            other=donor(self.s,k,2)
            z=self.s[-1][0].reshape(2,32,192)
            q=other[-1][0].reshape_as(z)
            self.assertTrue(torch.equal(q[:,:,:96],(flip(z) if k in ("give_keys","give_panel","give_all") else z)[:,:,:96]))
            self.assertTrue(torch.equal(q[:,:,96:],(flip(z) if k in ("give_values","give_panel","give_all") else z)[:,:,96:]))
            for a,b in zip(self.s,donor(other,k,2),strict=True):
                self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b,strict=True)))

    @torch.no_grad()
    def test_query_restored_even_on_error(self):
        before,_=self.net(self.prompt,self.s)
        with self.assertRaises(ValueError):
            with intervene(self.net,2,"freeze_rp","give_queries"):
                self.net(self.prompt,self.s)
                raise ValueError("interrupted")
        after,_=self.net(self.prompt,self.s)
        self.assertTrue(torch.equal(before,after))
        self.assertFalse(self.net.probe._forward_hooks or self.net.address._forward_hooks)
        for name in ("deposit","read","eligible"):
            self.assertNotIn(name,vars(self.net))
