import unittest
import numpy as np
from canopy_cell import birth,refresh,locked,LIMIT
from canopy_cases import cases,lock
from canopy_run import LOCK


class CanopyTest(unittest.TestCase):
    def setUp(self):
        self.rgb=np.zeros((450,800,3),np.uint8)
        self.rgb[128:133,83:88]=(217,155,45)
        self.xy=np.array([[150,150],[306,157],[550,161]])
        self.start=birth(self.rgb,self.xy)

    def test_sized(self):
        self.assertEqual(self.start.samples.size,459*3)
        self.assertEqual(self.start.age.size,459)
        self.assertEqual(lock(),LOCK)
        d=list(cases("new"))
        self.assertEqual(len({r["case"]["scene"] for r in d}),48)
        self.assertEqual(len({r["prompt"] for r in d}),192)

    def test_no_extra_light(self):
        v=self.rgb.copy()
        v[126:135,81:90]=99
        v[145,96]=(1,2,3)
        old=self.start
        for k in range(LIMIT):
            image,old,covered=refresh(v,old,(85,130),False)
            self.assertEqual(covered,25)
            self.assertTrue((image[128:133,83:88]==[217,155,45]).all())
            self.assertTrue((image[145,96]==[1,2,3]).all())
            self.assertTrue((image[126:128,81:90]==99).all())
            self.assertEqual(int(old.age.max()),k+1)
        self.assertIsNone(refresh(v,old,(85,130),False)[0])
        self.assertFalse(self.start.age.any())
        self.assertTrue((v[128:133,83:88]==99).all())
        visible=v.copy()
        visible[128:133,83:88]=(99,101,100)
        x,s,n=refresh(visible,old,(180,230),False)
        self.assertIs(visible,x)
        self.assertEqual(n,0)
        self.assertFalse(s.age.any())
        again=refresh(v,s,(85,130),False)[0]
        self.assertTrue((again[128:133,83:88]==[99,101,100]).all())

    def test_control_and_pressure(self):
        v=self.rgb.copy()
        v[126:135,81:90]=99
        y,_,_=refresh(v,self.start,(85,130),True)
        self.assertTrue((y[128:133,83:88]==[228,235,240]).all())
        a=np.array([1.,2.,.90],np.float32)
        self.assertTrue((locked(a,1)==[1,2,0]).all())
        self.assertGreater(a[2],.8)
        self.assertTrue(np.array_equal(locked(a,0),a))
