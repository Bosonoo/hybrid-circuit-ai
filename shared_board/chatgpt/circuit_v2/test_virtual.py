"""Regression cases for the independent, single-stream simulator wrapper."""
from dataclasses import replace
import unittest

import torch
from virtual_check import MOUSE,OTHER,OWNER,reproduce,sample
import device
import contract as io


class VirtualSafety(unittest.TestCase):
    def setUp(self):
        self.xy=torch.tensor([[90.,59.]])
        self.idle=device.neutral(io.rest(self.xy))
        self.click=self.idle._replace(buttons=torch.tensor([[1.,0.,0.]]))

    def test_previous_failures(self):
        for integer in (False,True):
            self.assertFalse(any(reproduce(integer).values()))

    def test_stuck_on_bad_values(self):
        for integer in (False,True):
            for field,bad in (("move",torch.tensor([0.5])),("move",torch.tensor([2])),
                              ("buttons",torch.tensor([[0.,.5,0.]])),("keys",torch.ones(1,1)),
                              ("velocity",torch.zeros(2)),("wheel",torch.tensor([1j])),
                              ("keys",self.idle.keys.long()),("velocity",torch.zeros(1,2).double()),
                              ("velocity",None),("buttons",torch.tensor([[0.,-1.,1.]]))):
                g=device.VirtualDevice(self.xy,integer)
                self.assertTrue(g.deliver(self.click,MOUSE).allowed)
                event=g.deliver(self.idle._replace(**{field:bad}),MOUSE)
                self.assertTrue(event.released.any())
                self.assertTrue(g.stopped)
                self.assertFalse(g.body.buttons.any())
                self.assertFalse(g.deliver(self.click,MOUSE).allowed)

    def test_bad_context(self):
        for bad in (None,replace(MOUSE,heartbeat=1),replace(MOUSE,frame_age=None),
                    replace(MOUSE,allowed_mouse="yes"),replace(MOUSE,focus="no")):
            guard=device.VirtualDevice(self.xy)
            guard.deliver(self.click,MOUSE)
            stop=guard.deliver(self.click,bad)
            self.assertFalse(stop.allowed)
            self.assertTrue(stop.released[0,0])

    def test_reacquire_before_switch(self):
        for integer in (False,True):
            g=device.VirtualDevice(self.xy,integer)
            g.deliver(self.click,MOUSE)
            self.assertTrue(g.deliver(self.idle,MOUSE).released.any())
            self.assertTrue(g.deliver(self.click,OTHER).pressed.any())
            self.assertFalse(g.deliver(self.idle,OWNER).allowed)
            self.assertFalse(g.body.buttons.any())
        step=self.idle._replace(move=torch.tensor([True]),velocity=torch.tensor([[.40,-.15]]))
        g=device.VirtualDevice(self.xy,integer=True)
        g.deliver(step,MOUSE)
        self.assertTrue(g.body.residual.any())
        self.assertFalse(g.deliver(step,OTHER).allowed)
        self.assertFalse(g.body.residual.any())
        self.assertTrue(torch.equal(g.body.cursor,self.xy))

    def test_malformed_restore_never_holds(self):
        for bad in (self.xy.long(),torch.tensor([[float("inf"),5.]]),torch.zeros(2,2),
                    torch.tensor([[.9,45.]]),None):
            g=device.VirtualDevice(self.xy)
            g.deliver(self.click,MOUSE)
            with self.assertRaises(ValueError):
                g.restore_released(bad)
            self.assertTrue(g.stopped)
            self.assertFalse(g.body.buttons.any())
            self.assertTrue(g.history[-1].released.any())

    def test_history_is_not_the_live_device(self):
        g=device.VirtualDevice(self.xy)
        row=g.deliver(self.click,MOUSE)
        row.applied.buttons.zero_()
        self.assertTrue(g.stop().released.any())

    def test_generated(self):
        for integer in (False,True):
            x=sample(1,integer,32)
            self.assertEqual(x["errors"],[])
            self.assertGreater(x["positive"],0)
            self.assertGreater(x["negative"],0)


if __name__=="__main__":
    unittest.main()
