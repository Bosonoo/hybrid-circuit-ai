"""COMPASS optics, scene split and information flow. Use synthetic practice cases."""
from pathlib import Path
import unittest
import copy
import os
import numpy as np
import torch
import compass_train as study
from compass_cell import image,bind,tick
from compass_world import make,d,Display,seal


class TestCompass(unittest.TestCase):
    def setUp(self):
        study.setup("cpu",1)

    def test_held(self):
        assert len(set(seal().values()))==9
        a,b=make("regular"),make("swapped")
        assert np.array_equal(a["side"],1-b["side"])
        assert np.array_equal(a["legend"],b["legend"][:,::-1])
        for k in ("tracks","start","answer"):
            assert np.array_equal(a[k],b[k])
        for name in ("regular","moved","added"):
            world=make(name)
            s=Display(world)
            s.t=s.horizon
            pixels=s.frame()
            h,pos=image(pixels)
            assert np.array_equal(pos.numpy(),world["positions"])
            if name=="regular":
                assert np.array_equal(h.numpy(),d.vision(pixels))
            assert np.array_equal(h[:,45:75].reshape(-1,2,5,3).numpy(),world["marks"][:,s.t,3:]/255.)

    def test_swaps(self):
        v=torch.randn(20,6)
        a=bind(torch.zeros_like(v),v,"held")
        assert torch.equal(bind(a,-v,"held"),a)
        b=bind(a,-v,"held","swap")
        assert torch.equal(b[::2],a[1::2]) and torch.equal(b[1::2],a[::2])
        assert not torch.equal(bind(a,-v,"direct"),a)

    def test_no_label(self):
        world=make("practice",1,16)
        core=study.old.build("both",1).eval().requires_grad_(False)
        w=core.matrix()
        eye,v=study.opening(core,w,world)
        altered=copy.deepcopy(eye)
        for k in ("side","answer","permit","legend","positions"):
            if k!="positions":
                altered.data[k]=1-altered.data[k]
        assert np.array_equal(eye.frame(),altered.frame())
        net=study.new(1)
        a,b,c,e=tick(core,net,"direct",v,eye.frame(),w)
        a1,b1,c1,e1=tick(core,net,"direct",v,altered.frame(),w)
        assert all(torch.equal(l,r) for l,r in zip((a,*b,*c,e),(a1,*b1,*c1,e1),strict=True))

    @unittest.skipUnless(os.environ.get("CHECK_COMPASS"),"local parents only")
    def test_parent(self):
        for arm in ("both","gru"):
            core,info=study.parent(Path(os.environ["CIRCUIT_V2_HOME"]),arm,1)
            assert info["weights"]>12000 and not any(v.requires_grad for v in core.parameters())
            cam,state=study.opening(core,core.matrix(),make("practice",1,2))
            net=study.new(1)
            for mode in ("direct","held"):
                out=tick(core,net,mode,state,cam.frame(),core.matrix())
                assert torch.isfinite(out[0]).all() and out[2][2].shape==(48,2,6)


if __name__=="__main__":
    unittest.main()
