"""Hidden swaps, physical receipt and optical competition on practice fixtures."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import contract as io
import mini_windows as ui
import width_world as w
import width as net


class Lesson(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.mix=np.array([[1,4,5,3],[2,3,5,7]])
        cls.source=w.TRAIN+100
        cls.table=w.table(cls.source,cls.mix,"base","cpu")
        cls.n=8

    def test_assignment_does_not_change_the_toolbar_or_hand(self):
        left,a,want=self.table
        right,b,reverse=w.table(self.source,self.mix,"reverse","cpu")
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(left[:-1],right[:-1],strict=True)))
        self.assertTrue(torch.equal(left.roles,1-right.roles))
        self.assertTrue(torch.equal(want,reverse.flip(1)))
        self.assertFalse(torch.equal(a,b))
        first,second=net.evidence(a)
        x,y=net.evidence(b)
        self.assertTrue(torch.equal(first,x))
        self.assertTrue(torch.equal(second,y.flip(1)))

    def test_optical_pairing_without_order(self):
        _,image,want=self.table
        stamps,profiles=net.evidence(image)
        votes=torch.stack(((profiles[:,:,4]<.2).float(),(profiles[:,:,4]>.2).float()),-1)
        self.assertTrue(torch.allclose(want,net.signals(stamps,votes).abs()))
        self.assertTrue(torch.allclose(want,net.signals(stamps.flip(1),votes.flip(1)).abs()))
        self.assertFalse(net.signals(stamps,torch.ones_like(votes)).any())
        self.assertFalse(net.signals(stamps[:,[0,0]],votes).any())

    def test_ambiguity_and_absence_in_practice(self):
        for mode in ("base","duplicate","absent"):
            batch,_,wanted=w.table(self.source,self.mix,mode,"cpu")
            shown=batch.frames[:,ui.TOOLS].float()/255.
            for k in (0,1):
                charge=net.spatial(shown,wanted[:,k].contiguous())
                self.assertEqual(bool(charge.any()),mode=="base")
                if mode=="base":
                    for i in range(self.n):
                        code=int(batch.roles[i,k])
                        at=(batch.identity[i,ui.TOOLS]==code).nonzero()[0,0]
                        x,y=batch.locations[i,ui.TOOLS,at]
                        self.assertEqual(float(charge[i,y,x]),1.)
                        self.assertEqual(int(charge[i].sum()),25)

    def test_physical_tool_determines_mark_size(self):
        board,_,_=self.table
        z=torch.zeros(self.n,dtype=torch.long)
        pos=torch.full((self.n,2),60.)
        body=io.rest(pos)
        class Stub:
            live=None
        start=Stub()
        start.body=body
        loop=w.begin(start)._replace(window=z+ui.SHEET,thick=board.roles[:,0].bool())
        from types import SimpleNamespace
        cmd=SimpleNamespace(buttons=body.buttons.clone(),keys=body.keys,velocity=torch.zeros_like(pos),
                            move=z.bool(),wheel=z)
        cmd.buttons[:,0]=1.
        after,_,_=w.apply(board,loop,None,cmd)
        expected=torch.where(loop.thick,9,1)
        self.assertTrue(torch.equal(after.canvas.flatten(1).sum(1),expected))

    def test_held_domains_only_share_words(self):
        trained=set(sum(w.practice(1),[]))
        for origin,n in [(w.CHECK,8)]+[(o,32) for o in w.DEV]:
            for stress in (False,True):
                q=w.instructions(origin,n,stress)
                self.assertEqual(len(q["requests"]),4*n)
                self.assertFalse(set(q["requests"])&trained)


if __name__=="__main__":
    unittest.main()
