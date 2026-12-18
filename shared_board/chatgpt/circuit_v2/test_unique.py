"""Check spatial competition, trigger direction and decision preservation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import torch
from pending import begin
from unique_light import attenuate,field,moments
from unique_lab import examples,solve


class Optics(unittest.TestCase):
    def test_positions_not_energy(self):
        a=torch.zeros(3,16,64)
        a[0,3:10,12:19]=1.
        a[1,3:10,3:10]=1.
        a[1,3:10,24:31]=1.
        a[1]*=.5
        c=moments(a,torch.zeros(3,2))
        self.assertEqual(c[0,1],c[1,1])
        self.assertLess(c[0,2],c[1,2])
        self.assertEqual(c[2].tolist(),[1.,0.,0.])
        self.assertTrue(torch.equal(c,moments(a.flip(2),torch.zeros(3,2))))
        self.assertTrue(torch.equal(c,moments(a.flip(1),torch.zeros(3,2))))

    def test_observed_failure_is_ambiguous_at_every_cursor(self):
        _,x,k=examples(1,0)
        value=solve(x,k)
        sample=torch.tensor([[.1,.25,.84]])
        band=torch.zeros(1,3,16,64)
        target=sample[:,:,None,None]
        def read():
            z=field(band,sample)
            # Sweep the actual two blue centres and the space between.
            cursor=torch.stack((torch.arange(12,36),torch.full((24,),8)),1)
            return (moments(z.expand(24,16,64),cursor) @ value).sigmoid()
        self.assertFalse((read()>=.5).any())
        band[:,:,5:12,18:25]=target
        self.assertTrue((read()>=.5).all())
        band[:,:,5:12,3:10]=target
        self.assertFalse((read()>=.5).any())

    def test_first_receipt_and_keep_cannot_be_created_or_removed(self):
        q=begin(torch.zeros(8,1))
        q.pending[1:]=1.
        q.checked[:]=1.
        q.checked[2]=-1.
        q.checked[3]=0.
        q.receipt[4]=1.
        q.talk.consent[:]=1.
        q.talk.consent[5]=-1.
        q.talk.consent[6]=0.
        self.assertIs(attenuate(q,torch.zeros(8,1)).talk,q.talk)
        self.assertTrue(torch.equal(attenuate(q,torch.ones(8,1)).checked,q.checked))
        reply=attenuate(q,torch.zeros(8,1))
        self.assertEqual(reply.checked[:,0].tolist(),[1.,0.,-1.,0.,1.,1.,1.,0.])
        self.assertTrue(torch.equal(q.pending,reply.pending))


if __name__=="__main__":
    unittest.main()
