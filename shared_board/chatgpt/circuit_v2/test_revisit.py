import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from types import SimpleNamespace
from revisit import scored,compare,torch


class Cases(unittest.TestCase):
    def test_cross(self):
        a=SimpleNamespace(pins=[0.,0.,-1.,0.,0.,0.,0.,.5])
        pairs=[(torch.tensor([[1.,2.,k,0.,0.,0.,0.]],dtype=torch.float64),
                 1.,.5-k,1,int(k<.5)) for k in (.25,.75)]
        o=compare(a,pairs)
        self.assertEqual([v["would"] for v in o],[0,1])
        self.assertEqual([v["same"] for v in o],[1,0])
        def y(visible,right,own):
            return dict(visible=visible,unaided=right,actual=own,strict=visible)
        self.assertEqual(scored([y(1,0,1),y(0,1,1)],o)["lower_bound"],.5)
        self.assertEqual(scored([y(1,0,1),y(0,0,0)],o)["lower_bound"],0.)
        self.assertEqual(scored([y(1,1,0),y(0,0,0)],o)["lower_bound"],-1.)
        with self.assertRaises(AssertionError):
            pairs[0][0][0,0]=2.
            compare(a,pairs)
    def test_mark(self):
        a=SimpleNamespace(pins=[0.]*7+[1.],slope=[0.]*7+[-2.])
        x=torch.zeros(1,7,dtype=torch.float64)
        o=compare(a,[(x,0.,-1.,1,0),(x,1.,1.,1,1)])
        self.assertEqual([v["would"] for v in o],[0,1])
        self.assertEqual([v["mark_only"] for v in o],[1,0])


if __name__=="__main__":
    unittest.main()
