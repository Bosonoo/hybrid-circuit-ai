"""Local optical memory, desk boundaries and isolation."""
import unittest

import numpy as np
from doorway_cases import scene
from doorway_world import Menu
from shutter_cell import MAP_BYTES,sense,TOP,END
from try_desk import ppm,validate,EXAMPLES


class Remember(unittest.TestCase):
    def setUp(self):
        self.old=np.zeros((100,800,4),np.uint8)
        self.image=np.full((450,800,3),50,np.uint8)

    def test_partial(self):
        a=self.image.copy()
        a[115:124,20:29]=0
        v,t=sense(a,self.old,(24,119))
        self.assertTrue(np.array_equal(v,a))
        self.assertFalse(t[5:14,20:29,3].any())
        v,s=sense(self.image,t,(29,119))
        self.assertTrue(np.array_equal(v,self.image))
        self.assertEqual(int(s[...,3].sum()),80000-36)
        self.assertFalse(self.old.any())

    def test_all_edges(self):
        _,full=sense(self.image,self.old,(24,32))
        self.assertEqual(full.nbytes,MAP_BYTES)
        for x in (6,190,793):
            for y in (6,TOP-4,TOP+3,143,END-1,END+3,443):
                a=self.image.copy()
                a[y-4:y+5,x-4:x+5]=0
                v,t=sense(a,full,(x,y))
                self.assertTrue(np.array_equal(v[TOP:END],self.image[TOP:END]))
                self.assertTrue(np.array_equal(t,full))
                self.assertTrue(np.array_equal(v[:TOP],a[:TOP]))

    def test_does_not_see_the_current_occluded_pixels(self):
        _,older=sense(self.image,self.old,(300,30))
        b=np.full_like(self.image,255)
        b[142:151,100:109]=0
        x,q=sense(b,older,(104,146))
        self.assertEqual(x[145,104,0],50)
        self.assertEqual(x[145,109,0],255)
        b[142:151,100:109]=191
        y,s=sense(b,older,(104,146))
        self.assertTrue(np.array_equal(y,x))
        self.assertTrue(np.array_equal(q,s))
        _,t=sense(b,s,(300,35))
        self.assertEqual(t[35,104,0],191)

    def test_render(self):
        w=Menu(np.zeros((2,95,16,8),np.uint8),scene(3),"Test")
        rgb=w.frame()
        _,old=sense(rgb,self.old,(w.x,w.y))
        w.x,w.y=w.tiles[0]
        w.x-=66
        w.y-=21
        visible=w.frame()
        self.assertFalse(np.array_equal(rgb[TOP:END],visible[TOP:END]))
        v,_=sense(visible,old,(w.x,w.y))
        self.assertTrue(np.array_equal(rgb[TOP:END],v[TOP:END]))
        self.assertFalse(np.array_equal(visible,v))

    def test_private_view(self):
        self.assertTrue(ppm(self.image).endswith(self.image.tobytes()))
        for text in ("", "    ", "a"*73, "\t", "b\n","\x00","\u2602"):
            with self.assertRaises(ValueError):
                validate(text)
        for text in (*EXAMPLES,"x"*72,"One line. "):
            self.assertEqual(validate(text),text)
