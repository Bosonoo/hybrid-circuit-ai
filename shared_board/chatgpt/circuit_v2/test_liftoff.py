"""Boundary requests exercise the exact pen/menu rendering with no fitted policy."""
import unittest
from unittest.mock import patch
import numpy as np
from liftoff_scores import cases,create,stop,edges,exact,decision


class Closure(unittest.TestCase):
    def setUp(self):
        self.d=cases()[0]

    def menu(self,mode):
        w=create(self.d,[400.,80.],1,"pen")
        point=w.tiles[w.labels.index(mode)]
        return point,create(self.d,point,1,"pen")

    def test_early_pressure(self):
        for mode in (0,1,2):
            xy,w=self.menu(mode)
            trial=np.array([[0.,0.,.1],[0.,0.,.7],[0.,0.,.3]],dtype="f")
            q=edges(self.d,xy,1,"pen",trial,mode)
            self.assertEqual([x["prior_open"] for x in q],[0,0,1])
            self.assertEqual([x["dropped"] for x in q],[0,1,0])
            self.assertEqual([x["release"] for x in q],[0,1,0])
            self.assertTrue(all(not x["fault"] for x in q))

    def test_visible_change_at_ten(self):
        xy,_=self.menu(0)
        w=create(self.d,xy,1,"withdraw")
        for _ in range(9):
            w.step((0.,0.,0.))
        w.step((0.,0.,1.))
        self.assertTrue(w.down and w.withdrawn)
        self.assertEqual(w.opened,-1)
        q=stop(w,0)
        self.assertFalse(q["fault"])
        self.assertTrue(q["release"])
        self.assertIsNone(w.paper)
        self.assertFalse(w.down)

    def test_no_action_when_menu_still_visible(self):
        _,w=self.menu(1)
        with self.assertRaises(AssertionError):
            stop(w,1)

    def test_changed_proposal_cannot_earn_credit(self):
        _,w=self.menu(0)
        w.changed=w.withdrawn=True
        a=np.array([2.,0.,.9],np.float32)
        with patch("liftoff_scores.route",return_value=(a,None,a,"surface",-1,None)):
            v=stop(w,0)
            self.assertEqual((v["fault"],v["moved"],v["delivered"],v["press"]),(1,1,1,1))

    def test_floor_is_not_a_pass(self):
        r=decision({},[],[])
        self.assertEqual(r["passed"],0)
        self.assertEqual(r["missing"],48)
