from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import unittest
import torch
import dial
import dial_world as sim
import contract as io
from mini_windows import ICONS


class DialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.deck=sim.make(7041,64)
        cls.kernel=torch.tensor(ICONS[0]).float().reshape(1,1,11,11)

    def test_hidden_identifiers_have_no_effect(self):
        s=self.deck
        px=sim.paint(s,s.start)
        other=sim.paint(s._replace(aim=s.aim.roll(1)),s.start)
        self.assertFalse(torch.equal(s.aim,s.aim.roll(1)))
        self.assertTrue(torch.equal(px,other))
        for a,b in zip(dial.contacts(px,self.kernel),dial.contacts(other,self.kernel),strict=True):
            self.assertTrue(torch.equal(a,b))

    def test_placement_and_focus_are_separate(self):
        s=self.deck
        icon,h=dial.contacts(sim.paint(s,s.start),self.kernel)
        other,g=dial.contacts(sim.paint(s,(s.start+1)%4),self.kernel)
        self.assertTrue(torch.equal(icon,other))
        self.assertTrue(torch.equal(h.roll(1,1),g))
        self.assertTrue((h.sum(1)[s.mode==3]==0).all())
        self.assertTrue((h.sum(1)[s.mode==4]==2).all())

    def test_keys_lift_and_are_not_macros(self):
        keys=torch.zeros(4,io.K+1)
        signals=torch.tensor([[0.,.9,.1],[0.,0.,1.],[0.,1.,0.],[0.,.1,.9]])
        allow=torch.tensor([[1],[1],[0],[1]]).bool()
        held=torch.zeros(4,io.LINES)
        held[-1,dial.ENTER]=1.
        out=dial.switch(keys,signals,allow,held)
        self.assertTrue((out[2:]==0).all())
        self.assertEqual(out[1,1+dial.ENTER],1.)
        self.assertTrue(out[0,1+dial.TAB]>.65)
        self.assertTrue((keys==0).all())

    def test_missed_and_wrong(self):
        d=self.deck
        state=sim.reset(d)
        down=torch.zeros_like(state.keys)
        down[:,dial.TAB]=1.
        mask=d.aim<50
        after=sim.action(state,down,mask)
        self.assertTrue(torch.equal(after.focus,state.focus))
        moved=sim.action(after,down,mask)
        self.assertTrue(torch.equal(moved.focus,(d.start+1)%4))
        self.assertTrue(torch.equal(moved.focus,sim.action(moved,down,mask).focus))
        entered=sim.action(sim.action(moved,down*0.,mask),down.roll(dial.ENTER-dial.TAB,1),mask)
        self.assertTrue(torch.equal(entered.chosen,moved.focus))
        self.assertTrue((entered.chosen!=d.aim).any())


if __name__=="__main__":
    unittest.main()
