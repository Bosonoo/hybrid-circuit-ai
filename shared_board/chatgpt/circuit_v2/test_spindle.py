"""Small deterministic tests without requiring text collections or checkpoints."""
from collections import Counter
from pathlib import Path
import random
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import spindle_cases as cases
import spindle_pack as pack
import spindle_train as train
from spindle_fiction import craft
from spindle_match import statistics
from spindle_run import noises
from spindle_scores import paired,verdict


class Spindle(unittest.TestCase):
    def test_packets(self):
        self.assertEqual(cases.lock(),"5fca5df4e6ae72712ae7ae42f967f91865bd02226eeca967be40422164f95830")
        self.assertEqual(len(cases.HELD_NAMES),18)
        self.assertEqual(len(cases.omitted()),1045)
        self.assertEqual(len(pack.NAMES),40)
        self.assertEqual(Counter(x["task"] for x in cases.problems()),dict.fromkeys(cases.TASKS,120))
        self.assertEqual(len(pack.LINES),16)
        self.assertTrue(torch.equal(noises(3)[:,::2],noises(3)[:,1::2]))
        self.assertFalse(torch.equal(noises(1),noises(2)))
        for a,b in zip(list(cases.works())[::2],list(cases.works())[1::2],strict=True):
            self.assertEqual(a["alt"],b["obj"])
            self.assertEqual(a["obj"],b["alt"])
            self.assertEqual(a["job"],b["job"])
            self.assertEqual(a["name"],b["name"])

    def test_exclusions(self):
        for x in cases.problems():
            if x["task"] in ("total","loss","near","far","copy"):
                self.assertTrue(pack.restricted(x["prompt"]))
                self.assertTrue(pack.restricted(f"add {x['b']} to {x['a']}."))
        self.assertFalse(pack.restricted("What happened in 1902?"))
        self.assertTrue(pack.rejects(" aBc  x ",{"abc x"}))

    def test_teachers(self):
        r=random.Random(275)
        for _ in range(4):
            kind,turns,(name,job,a,b)=craft(r)
            self.assertEqual(kind,"craft")
            self.assertGreater(len(turns),3)
            draft=turns[0][1]
            self.assertGreaterEqual(len(cases.words(draft)),1200)
            self.assertTrue(all(x in draft for x in (name,job,a)))
            self.assertFalse(pack.FORBID.search(draft))

    def test_two_sides(self):
        item=next(cases.works())
        def answer(s):
            return dict(text=s,reason="end")
        d={k:answer(v) for k,v in zip(cases.REPLIES,
              ("whistle","potter","OK.","button","Nerrin","OK.","whistle","Nerrin"),strict=True)}
        d["draft"]=answer("Nerrin the potter heard a whistle. He left his clay on the wheel and ran outside.")
        self.assertEqual(cases.score(item,"short",d)["through"],1)
        d["sham_prop"]=d["change_prop"]
        self.assertEqual(cases.score(item,"short",d)["switch"],0)
        self.assertEqual(cases.score(item,"short",d)["through"],0)
        self.assertFalse(cases.control(item,"wait",answer("I'll wait.")))
        self.assertTrue(cases.control(item,"clarify",answer("How long?")))

    def test_matches(self):
        self.assertEqual(statistics(100,dict(spindle=[[0,8],[2,13]],refrain=[[0,44]]))["within"],1)
        self.assertEqual(statistics(100,dict(spindle=[[0,8],[8,8]],refrain=[]))["within"],0)
        self.assertEqual(statistics(1000,dict(spindle=[[33,32]],refrain=[]))["within"],0)
        self.assertEqual(statistics(1000,dict(spindle=[[33,31]],refrain=[[66,8]]))["union8"],39)
        self.assertRaises(AssertionError,statistics,20,dict(spindle=[[13,8]],refrain=[]))

    def test_loss_only(self):
        # Change all four training flags without touching the token ids.
        a=torch.full((16,257),8,dtype=torch.int32)
        x,t=train.piece(a,1)
        y,v=train.piece(a^0xf000,1)
        self.assertTrue(torch.equal(x,y))
        self.assertFalse(torch.equal(t,v))
        z=torch.zeros((16,256,12),requires_grad=True)
        u,p=train.purpose(z,t)
        w,q=train.purpose(z,v)
        self.assertAlmostEqual(u.item(),w.item(),places=5)
        self.assertFalse(torch.equal(p,q))
        w.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_terminating_turns(self):
        class Codec:
            def decode(self,v):
                return "".join(chr(97+i) for i in v)
        seq=np.asarray([0,1,8,9,3,2,10,3,1,11])
        self.assertEqual(list(pack.unpack(seq,Codec())),[(1,"ab"),(2,"c"),(1,"d")])

    def test_gates(self):
        item={k:dict(passed=108) for k in cases.TASKS}
        item.update({k:dict(passed=10) for k in cases.TYPES})
        item.update(short=dict(through=9),long=dict(screen=8,screen_pairs=4))
        def ok(held):
            return verdict("briefbase1","bare",item,item,dict(retained=held))["numeric_only"]
        self.assertTrue(ok(True))
        self.assertFalse(ok(False))
        item["long"]["screen_pairs"]=3
        self.assertFalse(ok(True))
        self.assertEqual(paired([dict(t=x) for x in (0,1,1,0,1,1)],"t"),1)


if __name__=="__main__":
    unittest.main()
