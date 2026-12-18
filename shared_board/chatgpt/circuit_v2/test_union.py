"""Safeguards for a joint motor checkpoint and a scale-sensitive detector."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import torch
from fit_frame import calibrate
from join_union import compare_inheritance
import pane_world as w
import contract as io
from read_reply import conversation
from site_probe import estimate,same_half,both,audit
from sites import find


class Identity(unittest.TestCase):
    def test_different_inheritance(self):
        x=dict(config=dict(seed=3),model=dict(shared=torch.ones(2),v=torch.zeros(2),a=torch.ones(3)))
        y=dict(config=dict(seed=3),model=dict(shared=torch.ones(2),v=torch.ones(2),b=torch.ones(4)))
        def inspect():
            return compare_inheritance(x,y,["a"],["b"],["v"])
        self.assertEqual(inspect(),1)
        y["config"]["seed"]=2
        self.assertRaises(ValueError,inspect)
        y["config"]["seed"]=3
        y["model"]["shared"]=torch.ones(2,dtype=torch.float64)
        self.assertRaises(ValueError,inspect)
        y["model"]["shared"]=torch.tensor([1.,.99999])
        self.assertRaises(ValueError,inspect)

    def test_ranking_is_distinct_from_inspection(self):
        value=torch.tensor([[[[1.,0.,0.],[0.,.8,0.]]]])
        points=torch.zeros(1,8,2,dtype=torch.long)
        example=dict(image=value,large=points,small=points)
        evidence=audit(example,torch.tensor([[-16,0]]),16)
        self.assertEqual(evidence[0]["large_rank"],1)
        self.assertEqual(evidence[0]["large_spent"],8)
        self.assertTrue(evidence[0]["large_survived"])
        evidence=audit(example,torch.tensor([[-14,2]]),16)
        self.assertEqual(evidence[0]["large_rank"],0)
        self.assertFalse(evidence[0]["large_survived"])

    def test_twin_location_inside_one_half(self):
        owner=w.Owner("cpu")
        page=owner.image(conversation(4)[0][0],17431043)
        marker,_=calibrate(2)
        body=io.rest(torch.tensor([[76.,124.]]).repeat(4,1))
        for k in (16,20,24):
            scene,xy=w.board(page,17431043,"duplicate",8*k)
            alternate=same_half(scene,xy,19677,8*k)
            x,y=both(alternate,xy,"neighbours")
            self.assertTrue((x[:,0]//640==y[:,0]//640).all())
            self.assertTrue(((x[:,1]-y[:,1]).abs()>=k*8).all())
            light=w.reveal(alternate.frame,alternate,body,"nearest")[:,:1]
            output,_=estimate(light,marker)
            self.assertTrue(torch.equal(output["scale"],find(light,marker)))
            which="small" if k==20 else "large"
            self.assertTrue(torch.equal(output["scale"][:,5],output[which][:,5]))


if __name__=="__main__":
    unittest.main()
