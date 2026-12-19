import unittest
from types import SimpleNamespace
import torch
import lantern
import ocular


class HandMask(unittest.TestCase):
    def test_translation(self):
        lens=torch.tensor([[140.,30.,16.,0.,0.,1.],[200.,10.,32.,0.,0.,1.]])
        view=torch.rand(2,3,128,128)
        kernel=torch.randn(1,1,11,11)
        hand=torch.tensor([[41.,104.],[27.,83.]])
        absolute=hand*lens[:,2:3]/16.+lens[:,:2]
        global_obs=SimpleNamespace(cursor=absolute,pixels=torch.empty(2,3,1,1280))
        net=SimpleNamespace(filters=kernel)
        original=ocular.measure(view,kernel,hand)
        self.assertTrue(torch.equal(original,lantern.Halo.launch_view(net,view,global_obs,
                                                                   SimpleNamespace(lens=lens))))
        local=SimpleNamespace(cursor=hand,pixels=view)
        self.assertTrue(torch.equal(original,lantern.Halo.launch_view(net,view,local,None)))

    def test_no_extra_parameters(self):
        self.assertNotIn("__init__",lantern.Lantern.__dict__)
        self.assertNotIn("__init__",lantern.Halo.__dict__)
