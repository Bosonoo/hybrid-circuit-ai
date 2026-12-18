"""Tests for the opposing lesson and restart examiner."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import numpy as np
import torch
from alias_visits import OwnerPad
import lagoon_world as world
from lagoon_lessons import Inspector
from mature import RecentSpeed
import mini_windows as ui


class Pair(unittest.TestCase):
    def test_wells_are_the_same_before_and_after_a_swap(self):
        seen=set()
        for split,origins in world.SPLITS.items():
            for o in origins:
                doc=world.course(o)
                n=world.size(o)
                rolls=list(world.lessons(o,doc))
                self.assertEqual(len(rolls),36)
                self.assertEqual({x[1] for x in rolls},{"initial","other","correction","competitor","foreign"})
                self.assertEqual(len({q for row in doc["names"] for q in row}),34*n)
                self.assertTrue(np.array_equal(rolls[0][4],rolls[-1][4]))
                self.assertTrue(np.array_equal(rolls[0][4],np.roll(rolls[2][4],n,0)))
                rows=world.stories(o,doc)
                swap=world.stories(o,doc,"swap")
                board=world.desktop(rows,o,"cpu")
                twin=world.desktop(swap,o,"cpu")
                for x,y in zip(board,twin,strict=True):
                    self.assertTrue(torch.equal(*x.chunk(2)))
                    self.assertTrue(torch.equal(x,y))
                if split=="check":
                    self.assertEqual(rows[0]["request"],"Draw a lagoon house with a yellow door.")
                    self.assertEqual(rows[0]["ask"],"What about a red door?")
                    self.assertEqual(rows[0]["which"],0)
                for i,item in enumerate(rows):
                    target=item["a"]
                    idx=board.identity[i,ui.WELLS].tolist().index(target)
                    self.assertTrue(torch.equal(board.paint[i,idx],torch.tensor(world.UNSEEN[item["which"]])))
                    self.assertEqual(rows[i]["request"],swap[i]["request"])
                    self.assertNotEqual(rows[i]["a"],swap[i]["a"])
                    for area,xy in ((ui.SHEET,board.ribbon[i,idx]),(ui.WELLS,board.locations[i,ui.WELLS,idx])):
                        x,y=xy.int().tolist()
                        self.assertTrue((board.frames[i,area,:,y-3:y+4,x-3:x+4]
                                         ==board.paint[i,idx,:,None,None]).all())
                self.assertEqual(len(world.stories(o,doc,"denied")),2*n)
                self.assertNotEqual(rows[0]["request"],world.stories(o,doc,"untaught")[0]["request"])
                self.assertNotIn(o,seen)
                seen.add(o)

    @torch.no_grad()
    def test_no_transmission_from_privileged_inspector(self):
        pad=OwnerPad("cpu")
        net=RecentSpeed(1).eval()
        o=world.SPLITS["check"][0]
        doc=world.course(o)
        seen=Inspector(net,pad,doc,"cpu")
        sample=net.initial(8).slow[:,24:]
        before=sample.clone()
        for t in world.INSPECT:
            z,mask=seen.examine(sample,t)
            self.assertTrue(torch.equal(before,sample))
            self.assertFalse(any(mask))
            self.assertEqual(z["right"],0)
        for t,group,seed,sentences,rgb in world.lessons(o,doc):
            page=world.card(pad,sentences,rgb,seed,group=="foreign")
            self.assertTrue(torch.equal(*page.frame.chunk(2)))
            self.assertEqual(torch.equal(*page.sample.chunk(2)),t not in (0,2,35))
            self.assertEqual(bool(page.focus.all()),group!="foreign")


if __name__=="__main__":
    unittest.main()
