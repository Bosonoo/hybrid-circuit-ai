import copy
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from penname_cases import rows,ALPHABET,lock,demo,TICKS
from penname_cell import State,Print,detect,active,markers,letter,SIZE,GATE
from penname_world import Paper,segment
from penname_fit import LOCK


def surface(xy):
    return Paper(dict(left=80,top=211,pitch=32),xy)


class Test(unittest.TestCase):
    def test_registration(self):
        self.assertEqual(lock(),LOCK)
        for c in ALPHABET:
            trace,p=demo(c)
            self.assertEqual(trace.shape,(TICKS+1,2))
            self.assertTrue(np.array_equal(trace[[0,-1]],[[0,0],[32,0]]))
            self.assertEqual(p[-1],0.)
            self.assertLess(np.linalg.norm(np.diff(trace,axis=0),axis=1).max(),3.)
        self.assertEqual(letter(0),26)
        self.assertEqual(letter(66),letter(34))
        self.assertEqual(letter(1),-1)

    def test_optical_reading(self):
        for i in range(12):
            for position in ((80+i,185),(112+i,350),(6,6+i),(776+i,440)):
                field=surface(position)
                f=field.frame()
                self.assertTrue(np.array_equal(detect(f)[0],position))
                self.assertEqual(markers(f),(80,211,32))
                field.step((0,0,1))
                self.assertEqual(detect(field.frame())[1],1)
                self.assertEqual(field.pen,{position})
                field.step((3.,1.,0.))
                self.assertFalse(field.down)
                self.assertEqual(field.pen,{position})

    def test_absence_and_stop(self):
        field=surface((386,203))
        ink=Print(np.ones(SIZE,np.float32),1)
        self.assertTrue(active(field.frame()))
        field.cancel()
        a,s=ink.tick(field.frame(),State(),33)
        self.assertFalse(a.any())
        self.assertEqual(s.failed,1)
        self.assertEqual(ink.tick(field.frame(),s,44)[1],s)

    def test_geometry(self):
        self.assertEqual(segment((0,0),(5,5)),{(i,i) for i in range(6)})
        field=surface((45,102))
        hidden=copy.deepcopy(field)
        hidden.expected="entirely different"
        net=Print(np.ones(SIZE,np.float32),1)
        a,s=net.tick(field.frame(),State(),36)
        b,t=net.tick(hidden.frame(),State(),36)
        self.assertEqual(s,t)
        self.assertTrue(np.array_equal(a,b))
        self.assertLessEqual(np.linalg.norm(a[:2]),6.0001)


if __name__=="__main__":
    unittest.main()
