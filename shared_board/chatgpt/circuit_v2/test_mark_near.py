import unittest
import torch
import mark_near as optic
import mark_field


class NativeMask(unittest.TestCase):
    def test_overlapping_squares_equal_direct_measurement(self):
        g=torch.Generator().manual_seed(25321)
        body=torch.tensor([[120.,66.],[2.,3.],[1278.,718.]])
        light=torch.rand(3,1,720,1280,generator=g)
        patch,clear=optic.receptive(light,body)
        for k in (16,20,24):
            template=torch.rand(1,1,k,k,generator=g)
            points,w,side=optic.examine(patch,clear,body,template)
            self.assertEqual(points.shape,(3,(k+2)**2,2))
            for i in range(3):
                valid=((points[i]>=0)&(points[i]<=torch.tensor([1280,720])-k)).all(-1)
                ref=mark_field.visible(light[i:i+1],points[i:i+1,valid],template,body[i:i+1])
                self.assertTrue(torch.allclose(w[i,valid],ref[0],atol=1.e-6))
                self.assertFalse(w[i,~valid].any())

    def test_capture_missed_peak_and_reject_duplicate(self):
        template=(torch.arange(16)[None,:]//4+torch.arange(16)[:,None]//4)%2
        template=template.float()[None,None]
        light=torch.full((1,1,720,1280),.75)
        light[:,:,42:58,136:152]=.07*template+.75
        light[:,:,51:54,140:143]=.98
        cursor=torch.tensor([[141.,52.]])
        xy=torch.tensor([[[820,177]]])
        def peaks(w):
            return [(xy,torch.tensor([[w]]),torch.tensor([[16]]),template)]
        detected=optic.locate(light,peaks(.3),cursor)
        self.assertEqual(detected[0,:2].tolist(),[120.,42.])
        self.assertEqual(detected[0,5],1.)
        self.assertEqual(optic.locate(light,peaks(1.),cursor)[0,5],0.)
        self.assertEqual(optic.locate(light,peaks(.3),None)[0,5],0.)
