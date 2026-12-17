"""Matched live state checks. No answer strings are sent to the circuit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import unittest
import torch

import checkpoint as ck
import contract as io
import echo_world as e
import joint_visit as visit
from joined import Joined,JoinedEye
import linger
import paper_window as w
import surface as s


class Joins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ck.initialise(1)
        cls.net=Joined(1).eval()
        cls.pad=w.Pad("cpu")

    @torch.no_grad()
    def test_unused_truth(self):
        task=s.make(411723,[(s.SINGLE,s.NORMAL)]*6,"cpu")
        state=s.start(self.net,task)
        st=state._replace(t=state.t+25)
        a,r=linger.observe(task,st)
        b,z=linger.observe(task._replace(role=torch.zeros_like(task.role)),st)
        self.assertEqual(ck.differences(a,b),0)
        self.assertTrue((r.denied!=z.denied).all())
        self.assertEqual(ck.differences(self.net.tick(a,st.live),self.net.tick(b,st.live)),0)

    @torch.no_grad()
    def test_unchanged_body_and_live(self):
        lesson=e.make(self.pad,8210031,3,"learned",4)
        after,events=e.Bench(self.net,self.pad,lesson).run(lesson,count=2)
        state=w.initial(self.net,self.pad.image(["Q: Hi"]*4,8220001),after)
        task=s.make(826017,[(s.DOUBLE,s.NORMAL)]*4,"cpu")
        before=s.start(self.net,task,state)
        self.assertIs(before.live,after.live)
        self.assertIs(before.body,after.body)
        self.assertIs(before.live.recent,after.live.recent)
        self.assertEqual(tuple(events.shape),(4,12,len(e.Feedback._fields)))
        self.assertIsInstance(self.net.retina,JoinedEye)

    @torch.no_grad()
    def test_marking_errors(self):
        lesson=e.make(self.pad,8210111,3,"learned",4)
        f=torch.zeros((4,384,len(e.Feedback._fields)),dtype=torch.long)
        z=e.Feedback(*f.unbind(2))
        z.code.fill_(-1)
        z.down[:,::6]=1
        z.code[:,::6]=lesson.copies
        self.assertTrue(visit.acceptance(lesson,f).all())
        z.misorder[1,4]=1
        z.down[2,7]=1
        z.wrong[3,4]=1
        self.assertEqual(visit.acceptance(lesson,f).tolist(),[True,False,False,False])


if __name__=="__main__":
    unittest.main()
