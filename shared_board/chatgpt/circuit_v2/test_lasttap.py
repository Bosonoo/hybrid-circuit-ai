"""Test the evaluation controls without needing the private visual simulator."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

if __package__:
    from . import lasttap_run as r,lasttap_cell as c
else:
    import lasttap_run as r,lasttap_cell as c


class LastTapTests(unittest.TestCase):
    def test_splits_use_fresh_disjoint_names(self):
        rows=list(r.cases())
        independent=list(r.cases(52303))
        for z in (rows,independent):
            self.assertEqual(len(z),4)
            self.assertEqual(len({n for a in z for n in a["rename"]}),12)
        self.assertFalse({n for a in rows for n in a["rename"]}&{n for a in independent for n in a["rename"]})

    def test_measurement_ignores_page_header_and_uniform_level(self):
        base=np.zeros((450,800,3),np.uint8)
        self.assertTrue(np.array_equal(c.light(base),c.light(base+127)))
        base[:224]=255
        base[304:]=255
        self.assertFalse(c.light(base).any())
        base[224:232,:8,1]=128
        self.assertEqual(c.light(base).shape,(1000,))
        self.assertEqual(c.light(base).argmax(),0)

    def test_only_pointing_is_inhibited(self):
        image=np.zeros((450,800,3),np.uint8)
        old=np.array([.3,.5,.8],np.float32)
        model=object.__new__(c.Revised)
        model.coef=np.zeros(1001,np.float32)
        for idx in range(3):
            state=SimpleNamespace(channel=np.eye(3)[idx])
            with patch.object(c.HoldPage,"tick",return_value=(old,state)):
                for sign in (-1.,1.):
                    model.coef[-1]=sign
                    a,b=model.tick(image,None)
                    self.assertIs(b,state)
                    want=np.zeros(3) if sign<0 and idx==0 else old
                    np.testing.assert_array_equal(a,want)

    def test_tap_and_held_proposals_are_distinct(self):
        example=np.zeros((8,3))
        example[:,2]=[0,.65,.42,.36,.35,.51,.66,.53]
        measured=r.stats(example)
        self.assertEqual(tuple(measured[k] for k in ("down_edges","up_edges","remains","levels")),(2,1,1,2))
