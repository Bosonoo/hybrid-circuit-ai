"""Unit checks for paper_numerics. Pure arrays. No fitting or work directory."""
from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import paper_numerics as p


def null_weights():
    weights = {"embedding.weight":np.zeros((48,32))}
    for i in range(2):
        for key, shape in (("lag",32),("leak",32),("drive.weight",(96,32)),
                           ("mix.weight",(128,32)),("back.weight",(32,64)),
                           ("port.weight",(32,32))):
            weights[f"layers.{i}.{key}"]=np.zeros(shape)
    return weights


class Independent(unittest.TestCase):
    def test_uncharged_and_drive(self):
        weights=null_weights()
        net=p.LinkedRead(weights)
        initial=np.zeros((1,128))
        initial[0,[3,67]]=1.
        after, norm=net.step(initial,47)
        np.testing.assert_allclose(after,.5*initial,atol=1e-14)
        self.assertFalse(np.count_nonzero(norm))
        # A stored lag of .5 mixes with zero input, drive ln(3)/2, tanh=.5.
        # Independent of layer two, whose state is uncharged.
        initial[0,35]=.5
        weights["layers.0.drive.weight"][35,3]=2.*math.log(3)
        next_state,_=net.step(initial,47)
        self.assertAlmostEqual(next_state[0,3],.75)
        self.assertEqual(next_state[0,35],0.)
        self.assertAlmostEqual(next_state[0,67],.5)

    def test_scalar_path(self):
        w=null_weights()
        w["embedding.weight"][47,0]=1./math.sqrt(32.)
        w["embedding.weight"][6,0]=2.
        w["layers.0.drive.weight"][64,0]=1.
        w["layers.0.port.weight"][0,0]=1.
        w["layers.1.mix.weight"][0,0]=1.
        w["layers.1.mix.weight"][64,0]=.25
        w["layers.1.back.weight"][0,0]=1.
        n=lambda x:x/math.sqrt(x*x/32.+.00001)
        gate=lambda v:v/(1.+math.exp(-v))
        x=1.+n(.25)*gate(n(1.)/2.)
        z=x+gate(n(x))*n(x)/4.
        v=np.zeros((1,128))
        v[0,0]=.5
        result=p.LinkedRead(w).scores(v)
        self.assertAlmostEqual(result[0,5],2.*n(z),places=11)
        self.assertEqual(int(np.count_nonzero(result)),1)

    def test_boundary_and_joint_rival(self):
        a=np.zeros((4,23))
        a[:,2]=[0.,1.e-6,np.nextafter(1.e-6,2.),1.]
        self.assertEqual(p.winners(a)[0].tolist(),[23,23,2,2])
        a.fill(0.)
        a[:,3]=1.
        a[:,1]=[2.,1.,1.1,.5]
        a[3,2]=2.
        s=p.readings(a,[0,0,0],[1,2,3],3)
        self.assertEqual(s.tolist(),[[True,False],[True,True],[False,False]])

    def test_reverse_is_transpose_of_complement(self):
        class Pair:
            def scores(self,h):
                z=np.zeros((len(h),23))
                z[:,0]=h[:,0]
                z[:,1]=h[:,1]
                return z
        h=np.column_stack([np.arange(23)+1,np.arange(23)+.25])
        x,_=p.donor_matrix(Pair(),h,np.array([True,False]),False)
        y,_=p.donor_matrix(Pair(),h,np.array([False,True]),True)
        np.testing.assert_array_equal(x,y.T)
        self.assertEqual(int(x.sum()),253)


if __name__=="__main__":
    unittest.main()
