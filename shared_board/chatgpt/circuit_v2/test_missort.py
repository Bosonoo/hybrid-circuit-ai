"""Neutral parity, independent returns, first-word boundaries and no side effects."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from missort_cell import Return, ORIGINAL, again, POWER, LINKS, torch, ARMS


class Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(937659)
        self.old=torch.rand(6,15,32)*.125
        self.line=torch.eye(17)[list(LINKS)]
        self.z=torch.rand(6,17)*2-1
        self.order=torch.tensor([[4.,0,0,0],[0,4,0,0],[0,0,4,0],[0,0,0,4],[0,0,4,0],[0,0,2,2]])
        self.steps=torch.tensor([1,2,0,4,1,1])
        self.signal=torch.rand(6,256)
        self.args=(self.old,self.z,self.line,self.order,self.steps,self.signal,'joint')

    def test_parity(self):
        control=ORIGINAL(*self.args)
        for k in ARMS:
            v,p,a,s=Return(k)(*self.args)
            self.assertTrue(torch.equal(v[:3],control[0][:3]) and torch.equal(p[:3],control[1][:3]))
            self.assertTrue(torch.equal(v[5],control[0][5]) and torch.equal(p[5],control[1][5]))
            self.assertTrue(torch.equal(a,control[2]) and torch.equal(s,control[3]))
            self.assertEqual(torch.equal(v,control[0]),k not in ('value','both'))
            self.assertEqual(torch.equal(p,control[1]),k not in ('opening','both'))
            self.assertTrue(torch.equal(v[:,:5],self.old[:,:5]) and torch.equal(v[:,10:],self.old[:,10:]))

    def test_repeat(self):
        y,p,a,s=ORIGINAL(*self.args)
        v,q,_,_=Return('both')(*self.args)
        for n in (3,4):
            target=torch.nn.functional.normalize(self.signal[n,64:224].reshape(5,32),dim=-1,eps=.05)
            self.assertTrue(torch.allclose(v[n,5:10],torch.lerp(y[n,5:10],target,s[n]),atol=2e-6))
            self.assertTrue(torch.allclose(q[n],torch.lerp(p[n],POWER*self.line[2],s[n]),atol=2e-6))
        g=torch.linspace(0,1,1001)
        self.assertTrue(((again(g)>=g)&(again(g)<=1)).all())

    def test_failure(self):
        unit=Return('opening')
        unit(*self.args)
        with self.assertRaises(AssertionError):unit(*self.args)
        with self.assertRaises(AssertionError):Return('answer')


if __name__=='__main__':
    unittest.main()
