"""Independent observations, export parity, causal checks and tape audit."""
import unittest
from hashlib import sha256

import numpy as np
import torch

from porthole_cell import Controller
from porthole_light import CHROMA,CENTRES,cursor,see
from porthole_train import Model,verify,parameters
from porthole_run import examples,LIMIT
from porthole_scores import validate
from porthole_practice import TEST,REPEAT,PRACTICE


def frame(pressed):
    rgb=np.full((450,800,3),221,np.uint8)
    if pressed>=0:
        rgb[110:120,205:215]=CHROMA[pressed]
    return rgb


class Porthole(unittest.TestCase):
    def test_cursor(self):
        for v in (0,1):
            rgb=frame(v)
            xy,p=cursor(rgb)
            self.assertEqual(v,p)
            self.assertTrue(np.array_equal(xy,[210,115]))
            rgb[10:12,300:302]=CHROMA[v]
            self.assertEqual(cursor(rgb)[1],-1.)
        with self.assertRaises(ValueError):
            see(frame(0)[:,:799])

    def test_optical_mask(self):
        actor=Controller(parameters(Model("rc")),"rc")
        for pressed in (-1,0,1):
            rgb=frame(pressed)
            self.assertEqual(np.linalg.norm(see(rgb).cue),0.)
            rgb[145:152,56:61]=0
            view=see(rgb)
            self.assertGreater(np.linalg.norm(view.cue),.1)
            self.assertEqual(view.field.shape,(len(CENTRES),144))
            o,s,g=actor.tick(rgb,actor.initial())
            self.assertEqual(g,float(pressed>=0))
            self.assertLessEqual(np.linalg.norm(o[:2]),6.00001)
            mute,_,g=actor.tick(frame(pressed),s)
            self.assertTrue(np.array_equal(mute,np.zeros(3)))
            self.assertEqual(g,0.)

    def test_agreement(self):
        torch.manual_seed(81234)
        rng=np.random.default_rng(15)
        arrays={k:rng.normal(size=size).astype(np.float32) for k,size in
                (("cue",(32,144)),("field",(32,72,144)),("xy",(32,2)))}
        counts=[]
        for kind in ("rc","gru"):
            net=Model(kind)
            counts.append(sum(v.numel() for v in net.parameters()))
            self.assertLessEqual(verify(net,arrays),5.e-5)
        self.assertLess(abs(counts[0]/counts[1]-1),.01)

    def test_role_twins(self):
        self.assertFalse(set(PRACTICE)&set(TEST+(REPEAT,)))
        a=list(examples())
        self.assertEqual(len(a),208)
        for x,y in zip(a[::2],a[1::2],strict=True):
            self.assertNotEqual(x[3],y[3])
            self.assertEqual(x[:2]+x[-2:],y[:2]+y[-2:])

    def test_edges(self):
        for press,release in ((0,0),(14,0),(10,12)):
            tape=np.zeros((release or LIMIT,3),np.float32)
            if press:
                tape[press-1:release-1 if release else None,2]=.7
            row=dict(ticks=len(tape),down=press,up=release,held=int(press and not release),
                     correct=0,trial=sha256(tape.tobytes()).hexdigest())
            validate(tape,row)
            with self.assertRaises(AssertionError):
                validate(tape,dict(row,down=5))
            tape[0,0]=7
            with self.assertRaises(AssertionError):
                validate(tape,dict(row,trial=sha256(tape.tobytes()).hexdigest()))
