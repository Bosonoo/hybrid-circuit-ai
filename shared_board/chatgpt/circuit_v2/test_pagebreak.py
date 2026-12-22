"""PAGEBREAK unit checks. Do not use a trial history to set a boundary."""
from pathlib import Path
from collections import namedtuple
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pagebreak_scores import compare,tabulate
from pagebreak_run import Return

A=namedtuple("A","value level enable release")


class Mock:
    initial=deposit=currents=combine=None
    def attend(self,bank,cue):
        return A(bank.sum(-1),cue,cue+1.,cue-3.)


def sample():
    r={z:0 for z in ("initial","first","choice","levels","buttons","view","page","light","appeared",
                    "page_calls","opened","menu","menu_hits","raw","owner","loaded","exit_screen",
                    "before","visible")}
    r["menu"]=5
    return dict(part="write",receipt=r,cursor=(11.,0.),doc="example",text="Again.")


class Test(unittest.TestCase):
    def test_inactive(self):
        x=Mock()
        b=torch.ones(3,2,8)
        b[1]=0.
        cue=torch.tensor([.5,1.,0.])
        y=x.attend(b,cue)
        h=Return(x)
        out=h.attend(b,cue)
        for name in ("value","level","enable"):
            self.assertTrue(torch.equal(getattr(y,name),getattr(out,name)))
        self.assertEqual(out.release.tolist(),[40.,-2.,-3.])
        self.assertEqual(y.release.tolist(),[-2.5,-2.,-3.])
        self.assertEqual(h.attend(b[:1],cue[:1]).release.shape,(1,))

    def test_same_actions_until_inspection(self):
        r,s=sample(),sample()
        u=np.zeros((7,3))
        v=u.copy()
        self.assertEqual(compare(r,s,u,v)["matched"],1)
        v[6,1]=.7
        with self.assertRaises(AssertionError):
            compare(r,s,u,v)
        for item in (r,s):
            item["receipt"].update(view=1,light=1)
        s["text"]="New."
        self.assertEqual(compare(r,s,u,v)["changed_after_view"],1)
        v[2,1]=.7
        with self.assertRaises(AssertionError):
            compare(r,s,u,v)

    def test_separate_indirect(self):
        r,s=sample(),sample()
        s["receipt"]["before"]=1
        with self.assertRaises(AssertionError):
            compare(r,s,None,None)
        r["part"]=s["part"]="read"
        changes=compare(r,s,None,None)
        self.assertEqual(changes["different_history"],1)
        self.assertEqual(changes["changed_after_view"],0)
        self.assertEqual(compare(None,s,None,None)["added"],1)

    def test_spoiled_answer_cannot_cancel(self):
        item={k:0 for k in "write_own read_own success rest start aside write_strict read_strict".split()}
        base={k:0 for k in ("matched","changed","changed_after_view","different_history","absent","added",
              "pre_just","post_just","pre_attempts","post_attempts","pre_contact","post_contact")}
        for stem in ("pre_","post_"):
            for k in ("wrong","unsought","stuck","mistakes","unordered","twice"):
                base[stem+k]=0
        z=dict(base,condition="own",phase="write",matched=1,pre_valid=0,post_valid=1,changed_after_view=1)
        before=[item.copy() for _ in range(24)]
        after=[item.copy() for _ in before]
        for k in (0,1,2):
            after[k].update(write_own=1,success=1)
        self.assertEqual(tabulate(before,after,[z],1)["qualified"],1)
        self.assertEqual(tabulate(before,after,[z],0)["qualified"],0)
        self.assertEqual(tabulate(before,after,[dict(z,post_wrong=1)],1)["qualified"],0)
        before[3].update(write_own=1)
        self.assertEqual(tabulate(before,after,[z],1)["qualified"],0)


if __name__=="__main__":
    unittest.main()
