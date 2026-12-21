from itertools import product
from pathlib import Path
from unittest import TestCase,main
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinlight import delta,swap,dot
from schoolbook import OPEN,NEXT,skeleton


class Checks(TestCase):
    def test_fair_coin(self):
        for x,y in product((0,1),repeat=2):
            for a,b in product((-1,0,1),repeat=2):
                expected=(a+b)*(x+y)/2
                self.assertEqual(delta([x,y],[a,b])/2,x*a+y*b-expected)

    def test_hold_question(self):
        x=[-1.,2.,.9,.7,0.,.1,.9]
        y=[-1.,2.,.3,.2,0.,.1,.7]
        w=[1.,2.,4.,-4.,5.,0.,1.,1.]
        self.assertEqual(swap(x,y,w),dot(y,w))
        with self.assertRaises(AssertionError):
            swap(x,[1.]+y[1:],w)

    def test_skeleton(self):
        self.assertTrue(skeleton("Pex the weaver found a needle under the stairs.",OPEN))
        self.assertFalse(skeleton("Pex the weaver found a needle under the stairs.",NEXT))
        self.assertFalse(skeleton("Pex the weaver found a silver needle under the stairs.",OPEN))
        self.assertTrue(skeleton("Pex asked who had lost the needle.",NEXT))
        self.assertFalse(skeleton("Pex asked who had lost the needle?",NEXT))

if __name__=="__main__":
    main()
