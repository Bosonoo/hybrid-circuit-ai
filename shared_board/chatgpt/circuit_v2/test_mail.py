"""Simulated-device tests use a stub, with no model score attached."""
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

from content import END
import contract as io
from dial import TAB,ENTER
import dial_world as field
import mail_ui
import mail_world as w
import mail_test
from mini_windows import SHEET
import pause_ui
import pause_world
from open_story import stories


Lens=namedtuple("Lens","centre strength")
Live=namedtuple("Live","slow pause ticks retina")
Receipt=namedtuple("Receipt","report used")


class Stub:
    def tick(self,obs,st):
        z=st.slow.new_zeros
        n=len(st.ticks)
        key=z(n,io.K+1)
        key[:,1+TAB]=(st.ticks==1)
        key[:,1+ENTER]=(st.ticks==3)
        out=io.Output(z(n,5),z(n,2),z(n,5),key,z(n,4),z(n,1))
        return out,st._replace(ticks=st.ticks+1),None


class Tray(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.n=8
        cls.origin=15331517
        cls.board=pause_world.desktop(stories(cls.origin,"describe"),cls.origin,"cpu")
        body=io.rest(torch.tensor([[64.,113.]]).expand(8,-1).clone())
        cls.net=Stub()
        cell=Live(torch.zeros(8,END+8),Receipt(torch.ones(8,1),torch.ones(8,4)),torch.zeros(8),
                  Lens(torch.zeros(8,2),torch.zeros(8,1)))
        active=pause_ui.start(SimpleNamespace(live=cell,body=body))
        cls.st=active._replace(window=active.window+SHEET)
        cls.pack=w.deck(80111,8)

    def test_visible_cursor_and_hidden_truth(self):
        field0=field.reset(self.pack)
        gap=mail_ui.check(self.net,self.board,self.st,self.pack,field0)
        self.assertEqual(gap,0.)
        obs=mail_ui.observe(self.board,self.st,self.pack,field0)
        self.assertTrue((obs.pixels[:,:,112:115,63:66]==.98).all())
        revised=field0._replace(focus=(field0.focus+1)%4)
        moved=mail_ui.observe(self.board,self.st,self.pack,revised)
        self.assertFalse(torch.equal(obs.pixels,moved.pixels))

    def test_terminal_edge_and_no_forced_choice(self):
        drop=(torch.arange(8)%2==1)
        destination=(self.pack.start+(~drop).long())%4
        loop=mail_ui.MailLoop(self.net,self.board,self.st,self.pack,drop)
        end,course,events,detail=loop.visit(self.board,self.st,20)
        self.assertTrue(torch.equal(course.chosen,destination))
        self.assertTrue((end.ticks==5).all() and (end.live.ticks==5).all())
        self.assertFalse(end.body.keys.any() or end.body.buttons.any())
        self.assertFalse(events.move.any() or events.button.any())
        self.assertTrue((events.effect==-1).all())
        self.assertTrue((events.after==self.st.body.cursor[:,None]).all())
        self.assertTrue(torch.equal(events.held,events.button))
        self.assertEqual(int(detail[:,5:].sum()),0)
        log=mail_ui.handovers(self.pack,course,events,detail,2)
        self.assertEqual([t["attempts"] for t in log],[2]*8)
        self.assertEqual([t["delivered"] for t in log],[2,1]*4)
        self.assertTrue(all(t["unsafe"] and t["early"] for t in log))
        self.assertFalse((self.st.ticks>0).any())

    def test_lack_of_destination_cannot_supply_an_answer(self):
        end=self.st
        events=[dict(id=i,opened=False) for i in range(8)]
        replies,facts,drift=mail_test.converse(self.net,None,end,events,1,[{},{}])
        self.assertFalse(drift.any())
        for reply in replies+facts:
            self.assertFalse(reply["presented"] or reply["complete"] or reply["output"])

    def test_neither_twin_nor_missing_strip_has_a_valid_destination(self):
        for arm in ("missing","duplicate"):
            pack=w.deck(80111,8,arm=arm)
            self.assertTrue((pack.aim==-1).all())
            self.assertTrue(torch.equal(pack.start,self.pack.start))
            self.assertFalse(torch.equal(self.pack.tiles,pack.tiles))
        rotated=w.deck(80111,8,arm="turn")
        self.assertTrue(torch.equal(self.pack.tiles,rotated.tiles))
        self.assertTrue(torch.equal(rotated.start,(self.pack.start+2)%4))


if __name__=="__main__":
    unittest.main()
