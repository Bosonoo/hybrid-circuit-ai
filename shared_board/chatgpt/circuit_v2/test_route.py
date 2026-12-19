"""No fixture or checkpoint required. Compare training and inference arithmetic."""
import unittest
import numpy as np
import torch

if __package__:
    from . import parcel_route as route,hold_role as visual,parcel_world as world
else:
    import parcel_route as route,hold_role as visual,parcel_world as world


class RoleProducts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_native_and_export(self):
        for arm in ("GP4","PD4"):
            torch.manual_seed(3512)
            model=route.Routed(arm)
            params={k:x.detach().numpy() for k,x in model.state_dict().items()}
            a,b=model.start(1),visual.init()
            for text in ("Eli gives the star to Nia.","Sam keeps the boat.",
                         "Who gave the star away?","Who has the star now?"):
                x=world.optical(text)
                with torch.no_grad():
                    a,left=model.advance(torch.from_numpy(x[None,None]),a)
                    prior=b.bank.copy()
                    old=b
                    b,right=visual.step(params,b,x,arm)
                self.assertTrue(np.array_equal(old.bank,prior))
                np.testing.assert_allclose(left[0],right,rtol=2e-5,atol=2e-5)
                np.testing.assert_allclose(a.slow[0],b.slow,rtol=2e-5,atol=2e-5)
                np.testing.assert_allclose(a.bank[0],b.bank,rtol=2e-5,atol=2e-5)

    def test_grads_and_mask(self):
        for arm in ("GP4","PD4"):
            torch.manual_seed(3515)
            q=route.Routed(arm)
            x=torch.from_numpy(np.stack([world.optical(t) for t in (
               "Eli gives the lamp to Nia.","Who has the lamp now?")])[None])
            s,out=q.advance(x,q.start(1))
            self.assertEqual(tuple(s.bank.shape),(1,64,96))
            out.square().sum().backward()
            for p in (q.subject.weight,q.preference.weight,q.address.weight):
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(),0.)
            u,z=q.advance(x,s,False)
            self.assertIs(s,u)
            self.assertFalse(z.any())
            signal,values,key=q.listen(x)
            self.assertEqual(tuple(signal.shape),(1,2,136))
            self.assertEqual(tuple(values.shape),(1,2,2,96))
            self.assertTrue(torch.allclose(key.sum(-1),torch.ones(1,2)))
            self.assertFalse(key[x[:,:,:,0]==0].any())
