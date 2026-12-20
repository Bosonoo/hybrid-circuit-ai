import unittest
import numpy as np
import torch
import sundialr_world as w
import sundialr_fit as f


class Clock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rates(self):
        self.assertEqual(f.LOCK,w.seal())
        for a,k in [(1,'sparse'),(2,'normal'),(4,'dense')]:
            x=w.course(1,a)
            old=w.samples(w.histories(np.random.default_rng(w.SALT+a*128+1),32),k)
            self.assertEqual(w.code(x),w.code(old))

    def test_pulses(self):
        for i in (1,2,3):
            self.assertEqual(sum(w.course(i,k).clock.size for k in range(1,9)),8*64*51)
            for k in (1,2,3,4,6,8,88,335,906,1200):
                x=w.course(i,k)
                old=w.samples(w.histories(np.random.default_rng(w.SALT+k*128+i),32),"normal")
                np.testing.assert_array_equal(x.light[:,:,2].abs().sum(1),np.full((64,),6))
                for arr,a in zip(x[1:],old[1:]):
                    np.testing.assert_array_equal(arr[:,-1],a[:,-1])
                np.testing.assert_array_equal(x.light[::2,:,2:],x.light[1::2,:,2:])

    def test_controls(self):
        z=w.panel("second")
        for k in w.NOVEL[1:]:
            x=w.panel(k)
            self.assertEqual(x.light.shape,(256,76,10))
            for arr,a in zip(x[1:],z[1:]):
                np.testing.assert_array_equal(arr[:,-1],a[:,-1])
            np.testing.assert_array_equal(x.light[::2,:,2:],x.light[1::2,:,2:])
            self.assertTrue(np.all(np.diff(x.clock)>0))
            self.assertFalse(np.any(x.light.numpy()[x.clock%40!=0,2:9]))
        self.assertNotEqual(w.code(w.panel('mixed')),w.code(w.panel('thirds')))

    def test_gradients(self):
        x=w.course(1,8)
        for name in f.ARMS:
            m=f.new(name,1)
            q=f.update(m,f.optimizer(m),x)
            self.assertTrue(q["norm"]>0.)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
