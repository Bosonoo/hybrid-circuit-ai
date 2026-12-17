"""Key-produced image association tests on hand-built private pad light."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

import assembly
import checkpoint as ck
import contract as io
import echo_world as w
from optical_links import Echo
import paper_window
import release


class InkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ck.initialise(1)
        cls.pad=paper_window.Pad("cpu")
        if (release.HOME/"v2echo1/u001000.pt").is_file():
            cls.net,_=assembly.load("v2echo1/u001000.pt","cpu")
        else:
            cls.net=Echo(1).eval()

    def teacher(self,n=8):
        task=w.make(self.pad,8010037,2,"learned",n)
        b=w.Bench(self.net,self.pad,task)
        return task,b

    @torch.no_grad()
    def test_hidden_assignment_changes_nothing(self):
        task,b=self.teacher()
        obs=b.observe()[0]
        a=b.net.tick(obs,b.state.live)
        b.task=task._replace(style=task.style+1,rewire=~task.rewire,mark=~task.mark)
        new=b.observe()[0]
        self.assertEqual(ck.differences(obs,new),0)
        self.assertEqual(ck.differences(a,b.net.tick(new,b.state.live)),0)

    @torch.no_grad()
    @unittest.skipUnless((release.HOME/"v2echo1/u001000.pt").is_file(),"measured parent required")
    def test_write_strobe(self):
        task,b=self.teacher()
        st=b.state
        k,m=self.pad.teacher[ord("a")-32]
        keys=st.body.keys.clone()
        keys[:,k]=1.
        keys[:,io.K]=float(m)
        st=st._replace(clock=st.clock+2,pending=~st.pending,written=~st.written,
                      letter=st.letter+ord("a")-32,body=st.body._replace(keys=keys))
        b.state=st
        obs=b.observe()[0]
        before=io.detach(st.live,True)
        out,after,p=self.net.tick(obs,st.live)
        self.assertEqual(ck.differences(st.live,before),0)
        charge=after.recent.reshape(len(keys),64,8).norm(dim=-1)
        self.assertTrue(torch.all((charge>.5).sum(1)==1))
        self.assertEqual(ck.differences(after.slow,before.slow),0)
        self.assertEqual(ck.differences(after.charges.links,before.charges.links),0)
        self.assertEqual(ck.differences(after.recent,self.net.tick(obs,after)[1].recent),0)
        b.task=task._replace(mark=~task.mark)
        foreign=b.observe()[0]
        for v in (foreign,obs._replace(fresh=~obs.fresh),obs._replace(keys=keys*0.)):
            self.assertEqual(ck.differences(self.net.tick(v,before)[1].recent,before.recent),0)

    def test_state_capacity(self):
        model=self.net
        st=model.initial(2)
        d=model.dimensions(st)
        self.assertEqual(st.recent.shape,(2,16,32))
        self.assertEqual(sum(d["state"].values()),17601)
        self.assertEqual(d["additions"],338853)
        self.assertEqual(d["active_legacy"],5009543)


if __name__=="__main__":
    unittest.main()
