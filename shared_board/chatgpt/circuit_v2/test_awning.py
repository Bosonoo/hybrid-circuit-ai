from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from bookplate_cell import State
from awning_cell import Exposure,RoundTrip
from awning_world import cases,setup,lock
from awning_run import label,LOCK
from canopy_cell import birth


class LookAgain(unittest.TestCase):
    def test_split(self):
        self.assertEqual(lock(),LOCK)
        self.assertEqual(label(4,"same","last"),"r4")
        self.assertEqual(len({label(i,v,k) for v in ("same","move") for k in ("now","last","flat")
                              for i in range(48)}),288)

    def test_rotation(self):
        for k in ("same","move"):
            w=setup(np.zeros((6,95,16,8),np.uint8),cases()[4],k)
            tiles=list(w.labels)
            w.x,w.y=w.tiles[w.labels.index(2)]
            w.step(np.array([0.,0.,1.]))
            self.assertEqual(tiles,w.labels)
            self.assertFalse(w.viewing)
            w.step(np.zeros(3))
            self.assertTrue(w.viewing)
            self.assertEqual(w.choices,[2])
            self.assertEqual(w.labels,(tiles if k=="same" else tiles[1:]+tiles[:1]))
            w.step(np.zeros(3))
            self.assertEqual(w.visits,1)
            self.assertFalse(w.down)

    def test_changes(self):
        f=np.zeros((450,800,3),np.uint8)
        sites=np.array([[150,150],[350,162],[564,148]])
        t=birth(f,sites)
        f[8,8]=(96,65,126)
        s=State("page",None,3,0,False,3,None)
        agent=SimpleNamespace(w=None,emit=lambda *args:(np.ones(3),"next"),
                     take=lambda x,r:r._replace(choice=1,viewed=True))
        read=RoundTrip(agent,"last")
        with patch("awning_cell.locate",return_value=((85,130),False)), \
             patch("awning_cell.doors",return_value=(sites,np.array([38,55,35]))):
            a,x,b,r,n=read.move(f,Exposure(s,t))
            self.assertEqual((r,n),("aim",25))
            self.assertEqual(a[2],0)
            self.assertEqual(b[2],1)
            self.assertTrue(x.surface.age.any())
            f[8,8]=(116,76,51)
            _,y,_,_,m=read.move(f,x)
            self.assertEqual(m,0)
            self.assertFalse(y.surface.age.any())
            self.assertTrue(y.state.viewed)
            f[8,8]=(96,65,126)
            a,_,_,r,_=read.move(f,y)
            self.assertEqual(r,"exit")
            self.assertFalse(a.any())
