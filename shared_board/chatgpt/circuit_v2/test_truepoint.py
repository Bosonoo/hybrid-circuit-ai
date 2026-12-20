"""Practice-only checks for the optical and signal interventions."""
import sys
import unittest
import torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import truepoint_run as p
from compass_cell import image


class Trial(unittest.TestCase):
    def test_choices(self):
        v=torch.tensor([[.5,.5],[0.,0.],[.53,.47],[.2,.8]])
        self.assertTrue(torch.equal(p.compete(v),torch.tensor([[.5,.5],[0,0],[1,0],[0,1]])))

    def test_labels(self):
        for k in (1,1590):
            d=p.make("practice",1,k)
            cam=p.Display(d)
            cam.t=cam.horizon
            light,uv=image(cam.frame())
            ans=p.optical(light[:,45:75].reshape(-1,2,15))
            self.assertTrue((ans.sum(-1)==1).all())
            self.assertTrue(torch.equal(ans.argmax(-1),torch.from_numpy(d["legend"])))
            self.assertTrue(torch.equal(uv,torch.from_numpy(d["positions"]).float()))
            self.assertEqual(int(p.optical(torch.zeros(1,2,15)).sum()),0)

    def test_unaltered(self):
        d=p.make("practice",1,2)
        cam=p.Display(d)
        cam.t=cam.horizon
        light,uv=image(cam.frame())
        key=torch.ones(cam.n,6)/6
        old=p.Pathway()
        a=old(light,uv,key)
        for mode in ("original","identity"):
            b=p.Lens(old,mode)(light,uv,key)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))
        # At a single selected position the other position is immaterial.
        x=p.Lens(old,"alphabet_side")
        key=p.optical(light[:,45:60])
        u=uv.clone()
        u[:,1]=0
        self.assertTrue(torch.equal(x(light,uv,key)[0],x(light,u,key)[0]))


if __name__=="__main__":
    unittest.main()
