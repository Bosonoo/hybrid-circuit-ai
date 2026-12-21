"""Synthetic controls on replay identity, missing observations, and review safety."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import afterimage_cell as eye
from sightline_run import Hand
from sightline_scores import match


def row(c,t,dest,view="abc",when=1):
    return dict(receipt=dict(closed=c,first=0,initial=[1.,0.,0.],visible=view,before="one",menu=t,
                  loaded=int(dest>=0),opened=dest,down=0,wrong=0,double=0,early=0,menu_held=0,
                  complete=int(dest>=0),total_raw=when),
                part="intro",condition="own",cursor=[0,0],doc="",text="",stored="",draw=0)


class Read(unittest.TestCase):
    def test_no_press_on_afterimage(self):
        for score in (.15,.7):
            old=eye.State(1,None,0,0,False,0,None)
            prior=eye.Frame(*old,eye.unlit())
            host=SimpleNamespace(act=None,net=None,join=None,port=None,w=None,seed=5,birth=None,
                move=lambda rgb,s:(np.zeros(3),old._replace(closed=4)),
                emit=lambda *args:(np.array([.1,0.,score]),2))
            hand=Hand(host)
            with patch.object(eye,"locate",return_value=(np.array([29,29]),)), \
                 patch.object(eye,"aim",return_value=np.array([45,29])):
                move,after=hand.move(np.zeros((50,50,3),np.uint8),prior)
            self.assertEqual(after.closed,7 if score>.65 else 0)
            self.assertEqual(after.page,1 if score>.65 else 2)
            self.assertAlmostEqual(move[2],0. if score>.65 else score)
            if score>.65:
                self.assertFalse(move.any())
                self.assertTrue((after.surface.age==eye.EXPIRED).all())

    def test_optical_state_expires_and_clears_across_views(self):
        empty=eye.unlit()
        frame=np.ones((90,90,3),np.uint8)
        old=eye.advance(frame,(np.array([45,45]),),empty)
        occluded=frame.copy()
        occluded[45,50]=4
        p=(np.array([50,45]),)
        state=old
        for j in range(eye.MAXAGE+1):
            state=eye.advance(occluded,p,state)
            expected=1 if j<eye.MAXAGE else 4
            self.assertTrue((eye.covered(occluded,state)[45,50]==expected).all())
        occluded[8,8]=8
        self.assertTrue((eye.covered(occluded,eye.advance(occluded,p,old))[45,50]==4).all())
        self.assertTrue((empty.light==0).all())

    def test_match_and_stale_edge(self):
        o={"v":row(4,5,-1)}
        n={"v":row(5,9,0)}
        a={"v":np.zeros((5,3))}
        b={"v":np.zeros((9,3))}
        b["v"][8,2]=1
        def test():
            return match("v",o,n,a,b)
        self.assertTrue(test()["correct"])
        b["v"][4,2]=1
        with self.assertRaises(AssertionError):
            test()
        b["v"][4,2]=0
        b["v"][2,0]=1.
        with self.assertRaises(AssertionError):
            test()
        n["v"]=row(5,9,0,"other screen")
        self.assertEqual(test()["eligible"],0)

    def test_missing_and_new_are_scored(self):
        missing=match("a",{"a":row(4,4,-1)}, {},{}, {})
        self.assertEqual((missing["loss"],missing["eligible"],missing["absent"]),(1,0,1))
        new=match("a",{},{"a":row(5,4,1)},{},{})
        self.assertEqual((new["appeared"],new["added_wrong_menu"]),(1,1))


if __name__=="__main__":
    unittest.main()
