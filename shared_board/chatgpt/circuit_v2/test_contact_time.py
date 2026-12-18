"""Local actuator inhibition before the simulator or device can veto."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import contract as io
from contact_time import phase


class Timing(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.obs=io.rest(torch.zeros(1,2))
        self.out=io.Output(torch.tensor([[1.,0.,0.,0.,.8]]),torch.zeros(1,2),
            torch.tensor([[.738,.05,.0,.0,.0]]),torch.zeros(1,io.K+1),torch.zeros(1,4),torch.zeros(1,65))
        self.links=torch.ones(3)

    def effect(self,prior,writing=False,copying=False,drawing=False):
        word,copy,line=(torch.tensor([[v]]) for v in (writing,copying,drawing))
        return phase(self.out,self.obs,torch.tensor([prior]),word,copy,line,self.links)

    def test_new_ordinary_uses_the_current_modifier(self):
        self.out.keys[0,1+io.KEYS.index("Space")]=1.
        self.out.modifiers[0,0]=.92
        pressed,_=self.effect([0.,0.],True)
        self.assertFalse(pressed.modifiers.any())
        self.assertTrue(torch.equal(pressed.keys,self.out.keys))
        self.obs.keys[0,io.K]=1.
        self.out.modifiers[0,0]=.13
        pressed,_=self.effect([0.,0.],True)
        self.assertEqual(float(pressed.modifiers[0,0]),1.)
        self.links[0]=0.
        other,_=self.effect([0.,0.],True)
        self.assertTrue(torch.equal(other.modifiers,self.out.modifiers))

    def test_preparation_and_release_unaffected(self):
        self.out.modifiers[0,0]=.99
        y,_=self.effect([0.,0.],writing=True)
        self.assertTrue(torch.equal(y.modifiers,self.out.modifiers))
        self.out.modifiers.zero_()
        self.obs.keys[0,io.K]=1.
        z,_=self.effect([0.,0.],writing=True)
        self.assertFalse(z.modifiers.any())

    def test_copy_and_move_compete(self):
        self.assertTrue(io.propose(self.out,self.obs).move.all())
        y,_=self.effect([1.,1.],True,True)
        self.assertFalse(io.propose(y,self.obs).move.any())
        self.assertFalse(y.pressure.any())
        self.assertTrue(torch.equal(y.keys,self.out.keys))
        self.links[1]=0.
        control,_=self.effect([1.,1.],True,True)
        self.assertTrue(io.propose(control,self.obs).move.all())
        self.assertTrue(torch.equal(control.pressure,self.out.pressure))

    def test_one_weak_tick_prevents_contact(self):
        y,next_level=self.effect([.23,.0],drawing=True)
        self.assertFalse(io.propose(y,self.obs).buttons.any())
        self.assertTrue(torch.equal(next_level,self.out.pressure[:,:2]))
        self.links[2]=0.
        control,_=self.effect([.23,.0],drawing=True)
        self.assertTrue(io.propose(control,self.obs).buttons[0,0])

    def test_held_ink_never_waits_to_release(self):
        self.obs.buttons[0,0]=1.
        pressed,_=self.effect([0.,0.],drawing=True)
        self.assertTrue(io.propose(pressed,self.obs).buttons[0,0])
        self.out.pressure[0,0]=.3
        lifted,_=self.effect([1.,1.],drawing=True)
        self.assertFalse(io.propose(lifted,self.obs).buttons.any())

    def test_noncanvas_reset_does_not_route_other_gestures(self):
        y,z=self.effect([.5,.7])
        self.assertFalse(z.any())
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(y,self.out)))

    def test_does_not_strengthen_pressure(self):
        for i in range(11):
            for j in range(11):
                self.out.pressure[0,1]=i/10.
                y,_=self.effect([j/10.,j/10.],drawing=True)
                self.assertTrue((y.pressure<=self.out.pressure).all())
                self.assertTrue((y.pressure>=0.).all())


if __name__=="__main__":
    unittest.main()
