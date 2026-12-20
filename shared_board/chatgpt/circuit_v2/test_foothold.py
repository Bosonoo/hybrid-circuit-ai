"""Examples with known LP solutions, impossible joint queries and ties."""
import unittest
import numpy as np
from foothold_lp import (solve,certificate,margin_matrix,exact,bounds,validate,
                         KEYS,N,A,GAIN,TOL)


class Witness(unittest.TestCase):
    def test_known(self):
        for d,answer in (([[1,-1],[-1,1]],0.),([[5,1],[0,2]],5/3),
                         ([[-8,-4],[-3,-5]],-14./3.),([[0,0,0]],0.),
                         ([[-10,-8],[1,2],[.001,5]],-8),
                         ([[4],[10],[-.1]],-.1)):
            _,_,lo,hi,_=solve(d)
            self.assertLessEqual(lo,answer+1.e-10)
            self.assertGreaterEqual(hi,answer-1.e-10)
            self.assertLess(hi-lo,TOL)

    def test_corrupt(self):
        with self.assertRaises(ValueError):
            certificate(np.eye(2),np.array([-.1,1.1]),np.array([0.,1.]))
        with self.assertRaises(ArithmeticError):
            certificate(np.eye(2),np.array([1.,0.]),np.array([0.,1.]))

    def test_position(self):
        target=np.array([0,1,26,26,26,26,26])
        z=np.zeros((KEYS,N,A))
        z[:,2,26]=1.
        z[0,0,0]=1.
        z[0,1,0]=1.
        z[1:,0,1]=1.
        z[1:,1,1]=1.
        b=z.reshape(KEYS,N*A)
        d=margin_matrix(b,target)
        self.assertEqual(d.shape,(78,KEYS))
        q,p,lo,hi,_=solve(d)
        self.assertAlmostEqual(lo,0.)
        self.assertAlmostEqual(hi,0.)
        self.assertAlmostEqual(q[0],.5)
        z[0,1,0]=.5
        v=bounds(b[None],target[None])
        self.assertTrue(validate(b[None],target[None],*v))
        self.assertAlmostEqual(v[2][0,0],GAIN/7)
        z[0,1,0]=2.
        self.assertLess(solve(margin_matrix(b,target))[3],-1.)

    def test_stop(self):
        a=np.array([[4,26,26,26,26,26,26]])
        for raw,w in (([4,26,6,7,1,1,1],True),([4,1,26,26,26,26,26],False),
                      ([26,26,26,26,26,26,26],False)):
            self.assertEqual(bool(exact(np.array([raw]),a)[0]),w)
        with self.assertRaises(ValueError):
            margin_matrix(np.zeros((KEYS,N*A)),np.zeros(N))

    def test_random(self):
        r=np.random.default_rng(931)
        for i in range(60):
            d=r.normal(size=(13,8))
            d[:5]=d[5:10]
            d[-2:]=d[0]
            q,p,lo,hi,_=solve(d)
            # Swapping sides negates the value. Scale and translation
            # preserve the optimizing mixtures.
            x,y,fl,fh,_=solve(13.-.03*d.T)
            self.assertAlmostEqual(13.-.03*hi,fl,places=6)
            self.assertAlmostEqual(13.-.03*lo,fh,places=6)
            self.assertLessEqual(certificate(7.+2.*d,q,p)[0],7.+2.*hi+TOL)


if __name__=="__main__":
    unittest.main()
