import unittest
import numpy as np
from stationery_cases import cases,probes,lesson,lock,layout
from stationery_train import LOCK
from stationery_world import Tools
from stationery_cell import launch
from bookplate_cell import State
from canopy_cell import Reach
from penname_cell import GATE
from keyway_cell import locate

class Stationery(unittest.TestCase):
    def test_course(self):
        self.assertEqual(lock(),LOCK)
        self.assertEqual(len(probes()),144)
        for i in (1,2,3):
            self.assertEqual(sum(r.get("change",0) for r in lesson(i)),384)

    def make(self,branch=0,view="natural"):
        return Tools(np.zeros((6,95,16,8),np.uint8),cases()[0],(400.,205.),branch,view,layout(1,3501))

    def press(self,world,title):
        j=world.labels.index(title)
        world.x,world.y=world.tiles[j]
        world.step(np.array([0.,0.,1.]))
        self.assertIsNone(world.paper)
        self.assertEqual(world.opened,-1)
        world.step(np.zeros(3))

    def test_no_automatic_surface(self):
        for k in range(3):
            w=self.make(k)
            self.assertIsNone(w.paper)
            self.press(w,0)
            self.assertEqual(w.opened,0)
            self.assertFalse(w.paper.pen)
            image=w.frame()
            self.assertTrue(np.array_equal(image[4,4],GATE))
            self.assertFalse(locate(image)[1])
            page=object()
            s=State(page,None,0,0,False,0,None)
            self.assertEqual(launch(None,image,Reach(s,None)),(0,page))
            self.assertEqual(launch(None,image,Reach(s._replace(choice=1),None)),(-1,None))

    def test_unwanted_keyboard_visible(self):
        w=self.make(2)
        self.press(w,1)
        self.assertEqual(w.opened,1)
        self.assertIsNone(w.paper)
        self.assertEqual(w.text,"")

    def test_lost_focus(self):
        w=self.make(0,"withdraw")
        for i in range(10):
            w.step(np.zeros(3))
        self.assertTrue(w.withdrawn)
        self.assertIsNone(w.which())
        self.assertEqual(w.attempts,0)

    def test_opposed(self):
        for d in cases():
            if d["pair"]:
                a,b=d["requests"][:2]
                self.assertEqual(sorted(a.lower().rstrip(".").split()),sorted(b.lower().rstrip(".").split()))
                self.assertEqual(sorted(a),sorted(b))
                self.assertNotEqual(a,b)
