"""The losing pulse may only use the very next authorised observation."""
import unittest
import torch
import assembly
import bell
from bell_retry import arbitrate,CHOICES
import bell_session
import bell_world as w
import contract as io


class Conflict(unittest.TestCase):
    def test_one_more(self):
        request=torch.ones(3,2,dtype=torch.bool)
        voltage=torch.tensor([[-.003,-.007],[-.1,-.04],[-.01,-.01]])
        permit=torch.ones(3,dtype=torch.bool)
        issued,carry=arbitrate(request,voltage,torch.zeros_like(voltage),permit)
        self.assertEqual(issued.tolist(),[[False,True],[True,False],[True,False]])
        self.assertTrue(torch.equal(issued,~carry.bool()))
        another,future=arbitrate(~request,voltage,carry,permit)
        self.assertTrue(torch.equal(another,~issued))
        self.assertFalse(future.any())
        final,_=arbitrate(~request,voltage,future,permit)
        self.assertFalse(final.any())
        safety,_=arbitrate(request,voltage,carry,permit)
        self.assertTrue(torch.equal(another,safety))

    def test_lost_permit(self):
        p=w.deck(0)
        obs=w.frame(p,1,io.rest(p.scene.start),"pair")
        stale=obs._replace(fresh=torch.zeros_like(obs.fresh))
        absent=w.frame(p,1,io.rest(p.scene.start),"impostor")
        self.assertTrue(bell.lamp(obs)[1].all())
        v=torch.ones(w.BATCH,2)
        for o in (stale,absent):
            _,signal=bell.lamp(o)
            self.assertFalse(signal.any())
            action,next_one=arbitrate(v.bool(),v,v,signal)
            self.assertFalse(action.any())
            self.assertFalse(next_one.any())
            release,after=arbitrate(~v.bool(),v,next_one,~signal)
            self.assertFalse(release.any())
            self.assertFalse(after.any())

    def test_same_world(self):
        for j in range(4):
            self.assertEqual(w.proof(w.deck(j)),w.proof(w.deck(j,"cpu",bell_session.ORIGIN["dev"])))
            self.assertNotEqual(w.proof(w.deck(j)),w.proof(w.deck(j,"cpu",bell_session.ORIGIN["transfer"])))
        for arm,cls in CHOICES.items():
            self.assertIs(assembly.architecture("rehearse_bellr_"+arm),cls)


if __name__=="__main__":
    unittest.main()
