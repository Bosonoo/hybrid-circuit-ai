"""Two different paint histories with exactly the same question screen."""
from pathlib import Path
import sys
import unittest
from collections import namedtuple
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import tint_test as trial
import open_world as long
from open_story import stories
from pause_school import CHECK
import paper_window as paper
from canvas_scene import Desktop
from compare_school import predicted
import contract as io


class Counterfactual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_opposite_answers_same_question(self):
        rows=trial.plans()
        self.assertEqual(len(rows),16)
        pad=paper.Pad("cpu")
        now=pad.image([z["ask"] for z in rows],trial.QUESTION)
        before=long.render(pad,[z["instruction"] for z in rows],trial.COMMAND)
        for field in (*now,*before[1:]):
            self.assertTrue(torch.equal(*field.chunk(2)))
        diff=(before.frame[:8]-before.frame[8:]).abs().flatten(1)
        self.assertTrue((diff.sum(1)>0).all())
        for r,s in zip(rows[:8],rows[8:],strict=True):
            self.assertEqual((r["offer"]+r["noun"])%4,0)
            self.assertEqual((r["offer"],r["noun"]),(s["offer"],s["noun"]))
            self.assertNotEqual(r["truth"],s["truth"])
        self.assertEqual(rows[0]["ask"],"What would a red door look like?")

    def test_single_register_intervention(self):
        arm=namedtuple("Arm","first second")
        pause=namedtuple("Pause","pending")
        state=namedtuple("Live","arm pause memory")
        encounter=namedtuple("Entry","live body")
        x=torch.arange(64).reshape(16,4).float()
        m=torch.rand_like(x)
        s=encounter(state(arm(m,x),pause(torch.zeros(16,1)),m),x)
        a,b=[trial.intervene(s,k) for k in trial.ARMS[:2]]
        self.assertIs(a.live.arm.second,x)
        self.assertTrue(torch.equal(trial.shift(b.live.arm.second),x))
        self.assertIs(b.live.memory,m)
        self.assertIs(b.live.arm.first,m)
        self.assertTrue(torch.equal(a.live.pause.pending,b.live.pause.pending))
        self.assertFalse(bool(s.live.pause.pending.sum()))
        self.assertIs(b.body,s.body)

    def test_legacy_and_description_do_not_change_choices(self):
        a,b=[stories(CHECK,k) for k in ("legacy","describe")]
        for x,y in zip(a,b,strict=True):
            before={k:v for k,v in x.items() if k not in ("ask","clarify")}
            after={k:v for k,v in y.items() if k not in ("ask","clarify")}
            self.assertEqual(before,after)
            self.assertEqual(y["clarify"],predicted(y["alt"],y["b"]))
        self.assertEqual(b[0]["request"],long.EXACT)
        self.assertEqual(b[0]["clarify"],"It would be darker. Use red?")
        self.assertEqual(b[0]["responses"][0],"Switch to that one.")

    def test_mural_distinct_application_and_message_positions(self):
        d=Desktop(CHECK,8,"cpu")
        for k in ("application","owner"):
            self.assertEqual(len(set(map(tuple,d.address[k]))),8)
        x=io.rest(torch.tensor([[76.,124.]]*8))
        cursor=d.physical(x).cursor
        self.assertTrue(torch.equal(cursor-d.hand.place,x.cursor))
        previous=d.address
        d.slice(8)
        self.assertEqual(previous,d.address)


if __name__=="__main__":
    unittest.main()
