"""Training-time permission and local credit are independent switches."""
import unittest
import numpy as np
import torch

if __package__:
    from . import dioder_train as t,diode_world as w,dioder_scores as stats
else:
    import dioder_train as t,diode_world as w,dioder_scores as stats


class DioderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_permission_compares_answers_without_reading_the_treatment(self):
        from parcel_route import Routed
        x,y,_=(torch.from_numpy(np.stack(j)) for j in zip(*w.generate(2,12)))
        for f in ("PD4","GP4"):
            n=Routed(f)
            prior=n.advance(x[:,:4],n.start(len(x)))[0]
            previous=t.ask(n,prior,x[:,5:])
            self.assertFalse(t.missing(n,x,previous).any())
            z=x.clone()
            z[:,4]=x.roll(1,0)[:,4]
            self.assertTrue(torch.equal(t.missing(n,z,y),t.missing(n,x,y)))
            different=previous.clone()
            different[:,2,2]=(different[:,2,2]+1)%26
            self.assertTrue(t.missing(n,x,different).all())

    def test_gradient_only_applies_to_local_cues(self):
        from parcel_route import Routed
        x,y,_=(torch.from_numpy(np.stack(j)) for j in zip(*w.generate(3,12)))
        for f in ("PD4","GP4"):
            n=Routed(f)
            params=t.open_paths(n)
            self.assertEqual(len(params),3)
            self.assertEqual(t.learn_to_write(n,x,y,torch.zeros(len(x),dtype=torch.bool)).item(),0.)
            t.learn_to_write(n,x,y,torch.ones(len(x),dtype=torch.bool)).backward()
            for k,v in n.named_parameters():
                self.assertEqual(v.grad is not None,k.startswith(t.FIT_PREFIXES))
                if v.grad is not None:
                    self.assertTrue(torch.isfinite(v.grad).all() and v.grad.abs().max()>0.)

    def test_no_gain_declared_if_one_seed_is_worse(self):
        data=[dict(form="PD4",mode=m,split="repeat",panel="new",seed=k,n=128,accepted=n,
                   no_change=128,all_six=125,pass_all=False)
              for m,h in (("prior",[42,41,120]),("both",[81,92,119])) for k,n in enumerate(h,1)]
        self.assertEqual(len(list(stats.compared(data[:-1]))),1)
        final=list(stats.compared(data))[-1]
        self.assertGreater(final["points"],10.)
        self.assertFalse(final["useful"])
