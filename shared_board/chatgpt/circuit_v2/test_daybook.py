"""The desk setup and the timing fence. No archived weights needed."""
from pathlib import Path
import inspect
import unittest

import torch

from daybook_cell import DeskWriter,sample
from daybook_cases import (CAST,TYPES,ORDER,TRIALS,PATH,lock,scene,caps,subjects,name,query,grade_reply)
from daybook_run import FROZEN


class TestDaybook(unittest.TestCase):
    def test_seal(self):
        self.assertEqual(FROZEN,lock())
        self.assertEqual(len(list(subjects())),12)
        self.assertEqual((len(PATH),len(ORDER),len(TRIALS)),(9,12,4))

    def test_twins(self):
        values=list(subjects())
        for j,(a,b) in enumerate(zip(values[::2],values[1::2],strict=True)):
            self.assertEqual(a["name"],CAST[j][0])
            self.assertNotEqual(a["job"],CAST[j][1])
            self.assertNotIn(a["obj"],CAST[j][2:4])
            self.assertEqual(b["obj"],a["alt"])
            self.assertNotEqual(a["obj"],b["obj"])
            for phase in ORDER:
                self.assertEqual(scene(a,"short",phase),scene(b,"short",phase))
            for p in TYPES:
                self.assertEqual(scene(a,"short",p),scene(a,"short","draft"))
            for label in ["ack","prop","name"]:
                self.assertEqual(scene(a,"short","sham_"+label),scene(a,"short","change_"+label))
            for p in ("change_prop","change_name"):
                self.assertEqual(query(a,"short",p),query(a,"short",p.replace("change","sham")))

    def test_no_truncation(self):
        files=set()
        for x in subjects():
            for mode in ("short","long"):
                for p in ORDER:
                    key=name(mode,x,p)
                    self.assertNotIn(key,files)
                    files.add(key)
                    self.assertTrue(len(query(x,mode,p))<=72)
        self.assertEqual(caps("long","draft"),(4096,900000))
        self.assertEqual(caps("short","draft"),caps("long","item"))

    def test_excluded(self):
        scores=torch.zeros(4096)
        scores[104]=999
        mask=scores.bool()
        mask[104]=False
        mask[3]=True
        seed=torch.Generator().manual_seed(7).get_state()
        a,u=sample(scores,seed,mask)
        b,v=sample(scores,seed,mask)
        self.assertEqual(a,3)
        self.assertEqual(a,b)
        self.assertFalse(torch.equal(u,seed))
        self.assertTrue(torch.equal(u,v))

    def test_fork_grade(self):
        a=next(subjects())
        r=dict(text=a["alt"],reason="end")
        self.assertEqual(grade_reply(a,"short","change_prop",r),1)
        self.assertEqual(grade_reply(a,"short","sham_prop",r),0)
        r["reason"]="limit"
        self.assertEqual(grade_reply(a,"short","change_prop",r),0)

    def test_no_examiner(self):
        src=Path(__file__).with_name("daybook_cell.py").read_text(encoding="utf8")
        for v in ("daybook_cases","daybook_run","query(",".wish","answers","Editor","scene("):
            self.assertNotIn(v,src)
        self.assertEqual(list(inspect.signature(DeskWriter.act).parameters),["self","rgb","st"])


if __name__=="__main__":
    unittest.main()
