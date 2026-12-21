"""RANGE. The difference between a sampled mistake and a missing target."""
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from range_run import error,trace
from range_read import projected,nonlinearity
from collections import defaultdict
from earmarkr_scores import comparisons


class Visible(unittest.TestCase):
    def test_targets(self):
        x=[5,6,8,7,9,3]
        self.assertEqual(error(x,x,3),(-1,"exact"))
        for j,stage in enumerate(("name","name","name","transition","action","stop")):
            self.assertEqual(error(x[:j]+[77],x,3),(j,stage))

    def test_mask(self):
        seen=[]
        def net(token,state):
            seen.append(int(token[0,0]))
            logits=torch.zeros(1,1,4096)
            logits[...,4]=100
            logits[...,5]=5
            return logits,state
        mask=torch.zeros(4096,dtype=torch.bool)
        mask[[3,5,7]]=True
        actor=SimpleNamespace(net=net,port=SimpleNamespace(mask=mask))
        steps=trace(actor,(),[5,7,3],[3])
        self.assertEqual(seen,[2,5,7])
        self.assertEqual([r["rank"] for r in steps],[1,2,2])
        self.assertEqual([r["ties"] for r in steps],[1,2,2])
        self.assertGreater(steps[0]["sample"],steps[0]["p"])
        self.assertEqual(steps[0]["sampled_stop"],1)
        self.assertEqual(steps[-1]["effort"],1)

    def test_scale(self):
        x=np.array([[0.,0.,5.,25.,-40.,-320.,-1.,118.]])
        self.assertTrue(abs(projected(x,"rms")).max()<8**.5)
        self.assertTrue(abs(projected(x,"tanh8")).max()<=1.)
        self.assertEqual(nonlinearity(x)["crossed"],4)
        self.assertTrue(np.allclose(projected(np.zeros((1,8)),"rms"),0.))

    def test_matched(self):
        actors=("parent","cut","linked","prior")
        a=dict(opened=1,direct=0,corrected=1,unsafe=0,chat=1,own=1,all_checks=0,cancel=1)
        v={k:{name:dict(a,direct=int(k=="rms" and name=="linked")) for name in actors}
            for k in ("old","rms")}
        b={k:{name:dict(pair=val["direct"],distinct=1,switch=val["direct"]) for name,val in block.items()}
            for k,block in v.items()}
        result=comparisons(defaultdict(list),{},[v]*32,[b]*16)
        self.assertEqual(result["fixed"],16)
        self.assertEqual(result["vs_initial"],32)
        self.assertEqual(result["motor"],1)
        self.assertEqual(result["passed"],1)


if __name__=="__main__":
    unittest.main()
