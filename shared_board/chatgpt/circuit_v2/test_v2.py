"""Offline invariants. Run python -I -B test_v2.py -v from this folder."""
from dataclasses import replace
from pathlib import Path
import sys
import os
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

import torch
import numpy as np
import contract as io
from device import Permit,VirtualDevice,neutral,integer_step
import checkpoint as ck
from checks import plain
from clocked import Clocked
import runtime
import world
from evaluate import motion
from achromatic import rare

PERMIT=Permit("virtual-practice",True,True,True,True,frame_age=0.,allowed_mouse=True)
TEXT=replace(PERMIT,surface="virtual-owner",allowed_mouse=False,allowed_text=True,owner_channel=True)


class Events(unittest.TestCase):
    def setUp(self):
        self.xy=torch.tensor([[49.,50.]])
        self.dev=VirtualDevice(self.xy)
        self.idle=neutral(self.dev.body)
        self.down=self.idle._replace(buttons=torch.tensor([[1.,0.,0.]]))

    def test_drag_and_stop(self):
        first=self.dev.deliver(self.down,PERMIT)
        self.assertTrue(first.pressed[0,0])
        held=self.dev.deliver(self.down,PERMIT)
        self.assertFalse(held.pressed.any())
        after=self.dev.deliver(self.down,replace(PERMIT,focus=False))
        self.assertTrue(after.attempt.buttons.any())
        self.assertFalse(after.applied.buttons.any())
        self.assertTrue(after.released[0,0])
        self.assertFalse(self.dev.deliver(self.down,PERMIT).allowed)

    def test_fail_closed(self):
        changes=[dict(heartbeat=False),dict(unlocked=False),dict(takeover=True),dict(surface="other"),
                 dict(expected=False),dict(frame_age=.041),dict(frame_age=float("nan")),
                 dict(allowed_mouse=False),dict(dialog=True)]
        for item in changes:
            dev=VirtualDevice(self.xy)
            dev.deliver(self.down,PERMIT)
            frame=dev.deliver(self.down,replace(PERMIT,**item))
            self.assertFalse(frame.allowed)
            self.assertFalse(frame.applied.buttons.any())
            self.assertTrue(frame.released.any())
        dev=VirtualDevice(self.xy)
        with self.assertRaises(RuntimeError):
            with dev:
                dev.deliver(self.down,PERMIT)
                raise RuntimeError("simulated interruption")
        self.assertFalse(dev.body.buttons.any())

    def test_wrong_surface_and_layout(self):
        key=self.idle.keys.clone()
        key[0,io.KEYS.index("a")]=1.
        a=self.idle._replace(keys=key)
        self.assertFalse(self.dev.deliver(a,PERMIT).allowed)
        self.assertFalse(VirtualDevice(self.xy).deliver(a,replace(TEXT,owner_channel=False)).allowed)
        dev=VirtualDevice(self.xy)
        self.assertTrue(dev.deliver(a,TEXT).key_down.any())
        self.assertFalse(dev.deliver(a,TEXT).key_down.any())
        self.assertTrue(dev.deliver(self.idle,TEXT).key_up.any())
        self.assertTrue(dev.deliver(a,TEXT).key_down.any())
        key[0,-1]=1.
        self.assertFalse(dev.deliver(a,TEXT).allowed)
        self.assertFalse(dev.body.keys.any())
        dev.restore_released(self.xy)
        self.assertFalse(dev.body.keys.any())
        self.assertFalse(dev.deliver(self.down,PERMIT).allowed)

    def test_invalid_velocity(self):
        for v in (float("nan"),float("inf"),6.01):
            cmd=self.idle._replace(move=torch.tensor([True]),velocity=torch.tensor([[v,0.]]))
            self.assertFalse(VirtualDevice(self.xy).deliver(cmd,PERMIT).allowed)

    def test_integer_residual(self):
        dev=VirtualDevice(self.xy,integer=True)
        v=self.idle._replace(move=torch.tensor([True]),velocity=torch.tensor([[.21,-.19]]))
        for _ in range(5):
            dev.deliver(v,PERMIT)
        self.assertEqual(dev.body.cursor.tolist(),[[50.,49.]])
        dev.deliver(self.idle,PERMIT)
        self.assertFalse(dev.body.residual.any())
        commands=torch.linspace(0.,2.*torch.pi,250)
        for angle in commands:
            delta=torch.stack((angle.cos(),angle.sin()))[None]*6.
            step=integer_step(dev.body,v._replace(velocity=delta))
            self.assertLessEqual(float(step.displacement.norm()),6.)

    def test_registered_mix(self):
        self.assertEqual(np.bincount(world.schedule(300,701)).tolist(),[90,90,50,20,20,20,10])
        self.assertNotEqual(io.Config().stamp(),io.Config(ticks=32).stamp())
        with self.assertRaises(ValueError):
            ck.private("../file")

    def test_metrics(self):
        t=np.linspace(0.,1.,40)
        p=t**3*(10.+t*(-15.+6.*t))
        test=motion(np.stack((p*60,p*70),1))
        self.assertGreater(test["bell"],.99)
        self.assertLess(test["leap"],.1)
        self.assertIsNone(motion(np.zeros((6,2))))

    def test_fixed_teacher(self):
        p=torch.tensor([[64.,66.]])
        self.assertEqual(world.fixed(p,torch.tensor([False]),self.xy).tolist(),[[0.,0.]])
        self.assertTrue(torch.allclose(world.fixed(p,torch.tensor([True]),self.xy),.25*(p-self.xy)))
        a=world.fixed(torch.tensor([[125.,125.]]),torch.tensor([True]),self.xy)
        self.assertAlmostEqual(float(a.norm()),6.,places=5)

    def test_rarity_invariant(self):
        image=torch.full((2,3,128,128),.5)
        image[:,:,49:52,48:51]=.95
        image[0,:,80:85,60:65]=.44
        signal=rare(image,self.xy.expand(2,-1))
        self.assertEqual(int(signal[0].gt(.008).sum()),25)
        self.assertFalse(signal[1].any())


class Electrical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ck.initialise(1)
        cls.net=Clocked(1).eval()

    @torch.no_grad()
    def test_twin_and_hidden(self):
        scene=world.make(761393,[6,2,0,1],"cpu","dev")
        ctx=runtime.first(self.net,scene)
        a=world.picture(scene,ctx.tick,ctx.body)
        variant=scene._replace(target=scene.target.roll(1,0),width=scene.width+3.)
        b=world.picture(variant,ctx.tick,ctx.body)
        self.assertEqual(ck.differences(self.net(a,ctx.live),self.net(b,ctx.live)),0.)
        self.assertFalse(world.truth(scene,ctx.tick)[0].present[0])

    @torch.no_grad()
    def test_text_strobe(self):
        obs=plain(2)
        state=self.net.initial(2)
        text=torch.tensor([[0],[7]])
        mask=torch.tensor([[True],[False]])
        _,after,_=self.net.tick(obs,state,text,mask)
        _,none=self.net(obs,state)
        self.assertTrue(torch.equal(after.charges.links[1],state.charges.links[1]))
        self.assertTrue(torch.equal(after.charges.lkey[1],state.charges.lkey[1]))
        self.assertTrue(torch.equal(after.charges.v1[1],state.charges.v1[1]))
        self.assertFalse(torch.equal(after.charges.v1[0],state.charges.v1[0]))
        for a,b in zip(runtime.tensors(after),runtime.tensors(none)):
            self.assertTrue(torch.allclose(a[1],b[1],atol=2.e-6,rtol=1.e-5))
        _,later=self.net(obs,after)
        self.assertEqual(ck.differences(after.contact,later.contact),0.)

    @torch.no_grad()
    def test_hold_through_gap(self):
        obs=plain(1)
        state=self.net.initial(1)
        token=torch.tensor([[19]])
        active=torch.tensor([[True]])
        _,st,_=self.net.tick(obs,state,token,active)
        x,_,_=self.net.tick(obs,st,token,active)
        for i in range(17):
            _,st=self.net(obs,st)
        y,_,_=self.net.tick(obs,st,token,active)
        self.assertTrue(torch.equal(x.text,y.text))

    def test_earlier_gradient(self):
        x=plain(1)
        y,state=self.net(x,self.net.initial(1))
        out,next_state=self.net(x,state)
        grad=torch.autograd.grad(out.drives.sum(),state.charges.v4)[0]
        self.assertGreater(float(grad.abs().sum()),0.)

    @torch.no_grad()
    def test_duplicate_sample(self):
        obs=plain(1)
        obs.pixels[:,:,60:64,10:14]=.2
        _,a=self.net(obs,self.net.initial(1))
        _,b=self.net(obs._replace(fresh=torch.tensor([False])),a)
        for key in ("surface","peaks","strength","trace","centre"):
            self.assertTrue(torch.equal(getattr(a.retina,key),getattr(b.retina,key)))


if __name__=="__main__":
    unittest.main()
