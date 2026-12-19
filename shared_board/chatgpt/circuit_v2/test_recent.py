import unittest
import torch
import fit_recent as f
import fit_sift
import recent_world as w
import sift as s
import sift_recent as r


class Last(unittest.TestCase):
    def test_course(self):
        w.disjoint()
        self.assertEqual(len(w.lines(w.TRAIN)),24)
        self.assertEqual(len(w.lines(w.FRESH)),12)
        for learn,count in ((True,128),(False,96)):
            lesson=next(w.batches(learn))
            self.assertEqual(len(lesson["rows"]),count)
            self.assertEqual(sum(z["desired"] for z in lesson["rows"]),count//2)
            self.assertTrue(lesson["lamp"][:,-1].eq(0).all())

    def test_later(self):
        x=torch.zeros(2,s.BASE)
        a=x[:,:s.FEATURES].reshape(2,s.CELLS,s.WIRES)
        for i in (0,1):
            a[i,0,i]=a[i,1,i]=1.
            a[i,8,1-i]=a[i,9,1-i]=1.
        self.assertTrue(torch.equal(*s.features(x)))
        new=r.newer(x)
        self.assertAlmostEqual(float(new[0,0]/new[1,0]),2.)
        self.assertFalse(torch.equal(*new))
        self.assertTrue(r.newer(torch.zeros_like(x)).eq(0).all())

    def test_grouped_ridge(self):
        g=torch.Generator().manual_seed(897)
        x=torch.randn((3,11),generator=g).repeat(7,1)
        y=torch.arange(len(x))%5-2
        stats=f.Rows()
        for block,target in zip(x.chunk(3),y.chunk(3),strict=True):
            stats.append(block,target)
        expected=fit_sift.solve(x,y)[0]
        for earlier in (False,True):
            weights,counts=stats.solve(len(stats.sign),earlier)
            torch.testing.assert_close(weights,expected,rtol=0.,atol=1.e-7)
            self.assertEqual(counts["n"],int((y!=0).sum())*(4 if earlier else 1))
