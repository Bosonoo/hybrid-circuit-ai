"""FORUM. Parent parity, causal projection and numerical feedback checks."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from district_cell import build
from compass_cell import Pathway,tick as old
from forum_cell import KINDS,WIDTH,initial,tick
from forum_world import make,Display
from forum_train import (addition,count,course,raw_weights,step,optimizer)


class Unit(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        self.p=make("practice",1,17)

    def test_identity_budget(self):
        a,b=[addition(1,m) for m in KINDS]
        self.assertEqual(raw_weights(a),raw_weights(b))
        self.assertEqual(count(a),11360)
        self.assertEqual(WIDTH,80)
        self.assertTrue(torch.equal(b.wiring.T @ b.wiring,a.wiring))
        self.assertEqual(a.wiring.count_nonzero().item(),4)
        self.assertEqual(b.wiring.count_nonzero().item(),16)

    @torch.no_grad()
    def test_isolation(self):
        for mode in KINDS:
            net=addition(1,mode)
            x=torch.zeros(1,4,40)
            a,b=net.initial(1)
            b[:,0,0]=1.
            f,w=net.apply_step(x,(a,b))
            self.assertEqual(bool(f[:,1:].abs().sum()>0),mode=="shared")
            self.assertTrue(bool(w.abs().max()<=1))

    @torch.no_grad()
    def test_online_equals_batch(self):
        for parent in ("both","gru"):
            core=build(parent,1)
            motor=Pathway()
            net=addition(1,"shared")
            cam=Display(self.p)
            state=initial(core,net,cam.n)
            oldstate=state[0],state[-1]
            mat=core.matrix()
            inputs=course(self.p,core,mat)
            first,stored=net.sequence(*inputs)
            while cam.t<cam.length:
                frame=cam.frame()
                expected,oldstate,_,answer=old(core,motor,"held",oldstate,frame,mat)
                y,state,_,current=tick(core,mat,net,motor,frame,state)
                self.assertTrue(torch.equal(y,expected) and torch.equal(current,answer))
                self.assertTrue(torch.equal(state[0],oldstate[0]) and torch.equal(state[-1],oldstate[1]))
                if cam.t==cam.horizon:
                    self.assertTrue(torch.equal(first,current))
                    for v,r in zip(stored,state[1:3]):
                        torch.testing.assert_close(v,r,rtol=2e-6,atol=2e-6)
                cam.apply(y.numpy())

    def test_gradients(self):
        core=build("both",1)
        inputs=course(self.p,core,core.matrix())
        y=torch.from_numpy(self.p["answer"])
        for mode in KINDS:
            net=addition(1,mode)
            opt=optimizer(net)
            for j in (1,2):
                result=step(net,opt,j,inputs,y)
                self.assertTrue(np.isfinite(result["cost"]) and result["grad"]>0)


if __name__=="__main__":
    unittest.main()
