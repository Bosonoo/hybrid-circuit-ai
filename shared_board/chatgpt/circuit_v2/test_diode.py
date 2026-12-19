"""No fixture, no trained weights, no labels in the action signature."""
import unittest
import numpy as np
import torch

if __package__:
    from . import diode_world as d,diode_train as t,diode_eval as e
else:
    import diode_world as d,diode_train as t,diode_eval as e


class DIODE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_pairs_have_identical_starts(self):
        a,b=(d.panel(k,4,8) for k in (False,True))
        self.assertTrue(torch.equal(a[0][:,:10],b[0][:,:10]))
        self.assertTrue(torch.equal(a[1],b[1]))
        self.assertFalse(torch.equal(a[2],b[2]))
        self.assertTrue(all(set(x).isdisjoint(y) for x,y in zip(d.TRAIN,d.UNSEEN)))
        self.assertEqual(tuple(a[2].shape),(4,8,14,10))

    def test_open_follows_original_and_closed_keeps_bank(self):
        x,y,roles=(torch.from_numpy(np.stack(k)) for k in zip(*d.generate(2,12)))
        self.assertEqual(tuple(roles.tolist()),tuple(range(6))*2)
        for form in ("PD4","GP4"):
            torch.manual_seed(1105)
            m=t.Routed(form)
            score=t.futures(m,x,y)
            self.assertTrue(torch.isfinite(score).all())
            self.assertFalse(m.address._forward_hooks)
            g=t.Contact()
            test=t.mounted(m,g.state_dict(),form)
            with torch.inference_mode():
                test.contact.polarity.weight.zero_()
                test.contact.polarity.bias.fill_(1.)
                start=m.start(len(x))
                state,answer=m.advance(x,start)
                other,out=test.advance(x,start)
                self.assertTrue(all(torch.equal(u,v) for u,v in zip(state,other)))
                self.assertTrue(torch.equal(answer,out))
                test.contact.polarity.bias.fill_(-1.)
                halted,_=test.advance(x[:,4:5],state)
                self.assertTrue(torch.equal(halted.bank,state.bank))
                self.assertFalse(torch.equal(halted.slow,state.slow))
                self.assertTrue(torch.equal(halted.commits,state.commits))
                self.assertIs(test.advance(x,state,False)[0],state)
                trials=e.compare(test,*d.panel(False,4,8),"old","label")
                self.assertEqual(trials[-1]["exact_all"],4)
                self.assertEqual(trials[-1]["positive"],0)
                self.assertEqual(trials[-1]["allow_changes"],0)
