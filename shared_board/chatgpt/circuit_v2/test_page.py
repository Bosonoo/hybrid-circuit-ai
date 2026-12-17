"""Invariants for the visual input rail, the visitor and the scored keys."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
import torch.nn.functional as F

import assembly
import checkpoint as ck
import contract as io
from core import Core
import page
import paper_window as w
import read_reply
import release
from rail_core import RailCore
from sensor import Packet


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ck.initialise(1)
        cls.pad=w.Pad("cpu")

    def test_rail_equivalent(self):
        core=RailCore(1)
        base=Core(1)
        base.load_state_dict(core.state_dict())
        base.refresh()
        st=base.initial(6)
        t=torch.randint(65,(6,7))
        t[:,4]=0
        valid=torch.ones_like(t,dtype=torch.bool)
        valid[::2,3]=False
        s=torch.randn(6,7,160)
        r=F.one_hot(t,65).float().requires_grad_(True)
        y=core(s,st,r,valid)
        direct=base(s,st,t,valid)
        self.assertLessEqual(ck.differences(y,direct),1.e-6)
        y[1].sum().backward()
        self.assertTrue(torch.isfinite(r.grad).all() and r.grad.abs().sum()>0)
        self.assertEqual(int(r.grad[~valid].count_nonzero()),0)

    def test_discrete_derivative(self):
        t=torch.randn(8,65,requires_grad=True)
        x=page.current(t)
        self.assertTrue(torch.equal(x,F.one_hot(t.argmax(1),65).float()))
        (x*torch.randn_like(x)).sum().backward()
        self.assertTrue(t.grad.abs().sum()>0 and torch.isfinite(t.grad).all())

    @unittest.skipUnless((release.HOME/"v2page1/u001000.pt").exists(),"measured parent required")
    @torch.no_grad()
    def test_observation_only(self):
        net,d=assembly.load("v2page1/u001000.pt","cpu")
        pad=self.pad
        n=4
        a=pad.image(["Q: What is my favourite colour?\nA: "]*n,6100021)
        st=w.initial(net,a)
        st=st._replace(t=a.reveal+1)
        b=a._replace(drop=a.drop+15,focus=~a.focus)
        obs,_,allowed=pad.observe(a,st)
        other,_,forbidden=pad.observe(b,st)
        self.assertFalse(torch.equal(allowed,forbidden))
        self.assertEqual(ck.differences(obs,other),0)
        before=io.detach(st,True)
        expected=net.tick(obs,st.live)
        altered=net.tick(other,st.live)
        self.assertEqual(ck.differences(expected,altered),0)
        self.assertEqual(ck.differences(st,before),0)
        # The input is actually changed now. The current letter differs.
        diff=pad.image(["A: What is my favourite colour?\nA: "]*n,6100021)
        visible,_,_=pad.observe(diff,st)
        rival=net.tick(visible,st.live)
        self.assertTrue((expected[2].optical[:,-9]!=rival[2].optical[:,-9]).all())
        self.assertGreater(ck.differences(expected[1].charges,rival[1].charges),0)
        self.assertEqual(net.retina.checks.shape,(1024,2))

    @unittest.skipUnless((release.HOME/"v2page1/u001000.pt").exists(),"measured parent required")
    @torch.no_grad()
    def test_no_duplicate_boundary(self):
        net,d=assembly.load("v2page1/u001000.pt","cpu")
        pad=self.pad
        a=pad.image(["Q: Hello.\nA: "]*4,6100021)
        s=w.initial(net,a)
        s=s._replace(t=a.reveal)
        obs,_,_=pad.observe(a,s)
        _,live,_=net.tick(obs,s.live)
        stale=obs._replace(fresh=obs.fresh&False,age=obs.age+.08)
        y,z,p=net.tick(stale,live)
        self.assertFalse(p.optical[:,-10].bool().any())
        for field in ("links","lkey","v1","v_in"):
            self.assertTrue(torch.equal(getattr(live.charges,field),getattr(z.charges,field)))
        self.assertTrue(torch.equal(live.scan,z.scan))
        self.assertFalse(io.propose(y,s.body).keys.bool().any())

    @unittest.skipUnless((release.HOME/"v2page1/u001000.pt").exists(),"measured parent required")
    @torch.no_grad()
    def test_matching_end_question(self):
        pad=self.pad
        n=8
        questions,expected=read_reply.conversation(n)[-1]
        pane=pad.image(questions,6100021)
        self.assertEqual(len(set(expected)),n)
        self.assertTrue(torch.equal(pane.frame[:n//2],pane.frame[n//2:]))
        self.assertEqual(len(pane._fields),9)
        self.assertFalse(any(k in pane._fields for k in ("letters","question","expected","answer")))

    def test_scored_ordinary_edges(self):
        prompt="Q: Hello.\nA: "
        tape=torch.zeros((1,8,len(w.FIELDS)))
        tape[0,0,w.FIELDS.index("begin")]=1
        tape[0,0,w.FIELDS.index("choice")]=self.pad.charset.index("x")
        row=read_reply.analyse(self.pad,tape,[prompt],["x"])[0]
        self.assertTrue(row["internal"])
        self.assertFalse(row["typed"])
        self.assertFalse(row["complete"])


if __name__=="__main__":
    unittest.main()
