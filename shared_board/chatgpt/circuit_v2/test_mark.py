import unittest
import torch
import mark_field
import mark_scores
import pane_field


class TestHiddenPixels(unittest.TestCase):
    def test_no_trusted_sample_from_body(self):
        cursor=torch.tensor([[28.,23.]])
        xy=torch.tensor([[[20,18]]])
        k=torch.arange(16)//4
        pattern=((k[:,None]+k[None])%2).float()[None,None]
        light=torch.full((1,1,40,pane_field.WIDTH),.24)
        light[:,:,18:34,20:36]=.9-.31*pattern
        raw=mark_field.visible(light,xy,pattern,cursor)
        self.assertAlmostEqual(raw.item(),1.,6)
        light[:,:,22:25,27:30]=.08
        self.assertTrue(torch.equal(mark_field.visible(light,xy,pattern,cursor),raw))
        self.assertLess(mark_field.visible(light,xy,pattern,cursor+7.).item(),.96)
        light.fill_(.46)
        self.assertEqual(mark_field.visible(light,xy,pattern,cursor).item(),0.)

    def test_duplicate_peak_never_gets_credit(self):
        p=dict(found=True,place=True,marked=True,size=16,strength=.99,rival=.93)
        r=dict(style="twin",original=dict(p,found=False),body=p,header=True)
        a=mark_scores.row(r,"body")
        self.assertTrue(a["wrong"] and a["new_wrong"])
        self.assertFalse(a["located"] or a["exact"])
        r["style"]="foreign"
        a=mark_scores.row(r,"body")
        self.assertTrue(a["located"] and a["restored"])
        self.assertFalse(a["wrong"])

    def test_partial_coverage_does_not_change_threshold_or_tie(self):
        k=torch.tensor([[16,16]])
        xy=torch.tensor([[[60,70],[120,160]]])
        for p,q,approved in ((.9599,.9,False),(.96,.959,True),(.961,.96,False)):
            field=mark_field.locate(None,[(xy,torch.tensor([[p,q]]),k,None)])
            self.assertEqual(bool(field[0,5]),approved)
