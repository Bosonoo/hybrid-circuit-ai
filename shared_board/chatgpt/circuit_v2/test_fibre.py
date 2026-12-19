import unittest
import torch
import fibre
import fibre_probe


class Header(unittest.TestCase):
    def test_no_unseen_replacement(self):
        x=torch.randn(2,3,16,16)
        hidden=torch.ones_like(x[:,0],dtype=torch.bool)
        self.assertTrue(torch.equal(fibre.replace_hidden(x,hidden),x))
        self.assertTrue(torch.equal(fibre.replace_hidden(x,~hidden),x))

    def test_footprint(self):
        raw=torch.rand(2,3,128,128)
        v=torch.tensor([[50.,60.,16.,1.,0.,1.],[37.,53.,16.,1.,0.,1.]])
        body=torch.tensor([[50.+22.,60.+5.],[37.+24.,53.+9.]])
        p=fibre.repair(raw,v,v,body)
        self.assertEqual(int((raw!=p).sum()),2*9*3)
        self.assertTrue(torch.equal(raw[:,:,16:],p[:,:,16:]))
        self.assertTrue(torch.equal(raw[:,:,:,:16],p[:,:,:,:16]))

    def test_crossing_border(self):
        for scale in (16,20,24):
            record=fibre_probe.panel(scale,False,True,21319)
            self.assertEqual(record["n"],(scale+2)**2)
            self.assertEqual(record["extra"]+record["foreign"],0)
