"""Isolation, persistence, balancing and optimizer invariants on synthetic data."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import batch_pressure as fit
import checkpoint as ck
from core import S,WIDTH,VOCAB
import contract as io
import isolate_read
import linger
import pulse_fit
from pulse import Pulse
from rail_core import RailCore
from sensor import Packet
import surface


class Contacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ck.initialise(1)

    @torch.no_grad()
    def test_memory_drive_only(self):
        base=RailCore(1)
        cut=isolate_read.MutedRail(1)
        cut.load_state_dict(base.state_dict(),strict=True)
        n,t=4,3
        q=base.initial(n)
        q=q._replace(links=torch.rand_like(q.links))
        v1,v2=torch.rand(2,n,S*t+1,WIDTH)
        ids=torch.randint(VOCAB,(n,t))
        mask=torch.tensor([[True,False,True],[False,False,True],[True]*3,[False]*3])
        for text in (None,ids,F.one_hot(ids,VOCAB).float()):
            valid=None if text is None else mask
            ref=base.memory(v1,v2,q,text,valid)
            y=cut.memory(v1,v2,q,text,valid)
            self.assertEqual(ck.differences(ref[1:],y[1:]),0)
            if valid is None:
                self.assertTrue(torch.all(y[0]==.5))
                self.assertTrue(torch.equal(q.links,y[1]))
            else:
                self.assertTrue(torch.equal(ref[0][mask],y[0][mask]))
                self.assertTrue(torch.all(y[0][~mask]==.5))

    @torch.no_grad()
    def test_hidden_count_has_no_connection(self):
        m=Pulse(1).eval()
        task=surface.make(43213,[(surface.SINGLE,surface.NORMAL)]*4,"cpu")
        st=surface.start(m,task)
        st=st._replace(t=st.t+32)
        altered=st._replace(count=st.count+1,finished=~st.finished,steady=st.steady+7)
        a,e=linger.observe(task,st)
        b,z=linger.observe(task,altered)
        self.assertTrue((e.denied!=z.denied).all())
        self.assertEqual(ck.differences(a,b),0)
        self.assertEqual(ck.differences(m.tick(a,st.live),m.tick(b,altered.live)),0)
        # The trace only sees the release through body feedback.
        p0,v0=m.retina.sample(a,st.live.retina)
        press=a._replace(buttons=F.pad(torch.ones(4,1),(0,a.buttons.shape[1]-1)))
        p1,v1=m.retina.sample(press,v0)
        p2,v2=m.retina.sample(a,v1)
        p3,v3=m.retina.sample(press,v2)
        p4,v4=m.retina.sample(a,v3)
        self.assertTrue(torch.equal(v2.activity[:,72],torch.full((4,),.5)))
        self.assertTrue(torch.equal(v4.activity[:,72],torch.full((4,),.75)))
        self.assertEqual(p0.optical.shape[1],p4.optical.shape[1])

    def test_loss_and_progress(self):
        n=512
        net=Pulse(1).eval()
        opt=fit.Damped(net.unlock())
        x=torch.randn(n,182)
        labels=torch.randint(2,(n,5)).float()
        y=surface.Label(*labels.unbind(1))
        packet=Packet(None,x,None)
        cost,_,_=pulse_fit.objective(net,packet,y,None)
        t=fit.table_params(torch.cat((x,labels),1))
        val=t[3] @ F.binary_cross_entropy_with_logits(t[0],y.level,reduction="none")
        self.assertAlmostEqual(float(cost.detach()),float(val),places=5)
        prev=float(val)
        for _ in range(4):
            r=opt.step(t)
            self.assertLessEqual(r["loss"],prev+1.e-5)
            prev=r["loss"]
        self.assertLess(prev,float(val)-.1)
        self.assertEqual(ck.position(io.Config(stage="pulse_newton",ticks=128),32),4096)


if __name__=="__main__":
    unittest.main()
