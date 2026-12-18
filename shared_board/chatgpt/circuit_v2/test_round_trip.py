from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import unittest
from types import SimpleNamespace
import contract as io
from dial import TAB,ENTER
import dial_world
import mail_world
from round_test import window
from round_ui import reverse,allowed


class TestRound(unittest.TestCase):
    def test_reverse(self):
        deck=mail_world.deck(513,8)
        changed=reverse(deck)
        idx=torch.arange(8)
        self.assertTrue(torch.equal(deck.tiles[idx,deck.aim],changed.tiles[idx,changed.aim]))
        self.assertTrue(torch.equal(deck.start,changed.start))
        self.assertTrue((changed.aim!=deck.aim).all())
        missing=mail_world.deck(519,8,arm="missing")
        self.assertTrue((reverse(missing).aim==-1).all())

    def test_inhibit(self):
        a=torch.zeros(5,io.LINES)
        a[0,TAB]=1
        a[1,ENTER]=1
        a[2:,:]=1
        a[3:,TAB]=0
        a[4,ENTER]=0
        b=allowed(a)
        self.assertTrue(torch.equal(a[:2],b[:2]))
        self.assertFalse(b[2:].any())
        self.assertTrue((b<=a).all())

    def test_glass(self):
        import room_world
        field=room_world.Glass(*(torch.arange(8)[:,None].repeat(1,2)+i for i in range(5)))
        stage=SimpleNamespace(n=8,art=field,letter=field,device="cpu")
        idx=torch.tensor([2,3,11,19,8,5])
        seen=window(stage,idx)
        self.assertTrue(torch.equal(seen.hand.place,field.place[idx%8]))
        before=io.rest(torch.zeros(len(idx),2))
        self.assertTrue(torch.equal(seen.physical(before).cursor,seen.hand.place))
        self.assertFalse(before.cursor.any())

    def test_choice_after_drop(self):
        deck=mail_world.deck(517,8)
        now=dial_world.reset(deck)
        cap=torch.ones(8,dtype=torch.bool)
        keys=torch.zeros(8,io.LINES)
        keys[:,ENTER]=1
        early=dial_world.action(now,allowed(keys),cap)
        self.assertFalse((early.chosen>=0).any())
        delivered=dial_world.action(early,allowed(keys),cap)
        self.assertTrue(torch.equal(delivered.chosen,now.focus))
        self.assertTrue((delivered.chosen!=deck.aim).any())
        self.assertTrue((delivered.misses==1).all())


if __name__=="__main__":
    unittest.main()
