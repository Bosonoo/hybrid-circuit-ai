"""FORUM control interventions, with a practice episode only."""
import unittest
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from forum_run import KINDS,BASE,alternative,trial,menu,name_of,trace_key
from forum_train import addition,make
from district_cell import build
from compass_cell import Pathway
from compass_run import trial as earlier


class Runner(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(107)

    def test_exchange(self):
        state=[torch.rand(4,5) for _ in range(3)]+[torch.zeros(4,6)]
        q=alternative(state,"swap",None)
        for i in (0,1,3):
            self.assertTrue(torch.equal(q[i],state[i]))
        self.assertTrue(torch.equal(q[2],state[2][[1,0,3,2]]))
        other={"slow":state[2]+2,"intent":torch.eye(6)[:4]}
        a=alternative(state,"foreign",other)
        self.assertTrue(torch.equal(a[2],q[2]+2))
        a=alternative(state,"foreign_intention",other)
        self.assertTrue(torch.equal(a[-1],other["intent"][[1,0,3,2]]))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a[:3],state[:3])))

    def test_paths(self):
        expected=list(menu())
        self.assertEqual(len(set(name_of(*v) for v in expected)),len(expected))

    def test_baseline(self):
        world=make("practice",1,5)
        core=build("both",1)
        motor=Pathway()
        prior,_=earlier(core,motor,world,"held","normal")
        for kind in KINDS:
            net=addition(1,kind)
            trace,proof,n=trial(world,core,net,motor,BASE,"normal")
            self.assertEqual(n,3)
            self.assertEqual(proof,trace_key(prior))
            other,duplicate,n=trial(world,core,net,motor,kind,"sham")
            self.assertEqual(proof,duplicate)
            self.assertTrue(np.array_equal(trace["commands"],other["commands"]))


if __name__=="__main__":
    unittest.main()
