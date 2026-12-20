"""Synthetic current histories only."""
import unittest
import torch

from swatch_run import (trace,pairs,layout,FRESH,OLD,WORDS,N,LIMIT,SITES)


class Histories(unittest.TestCase):
    def test_changes(self):
        d=layout()
        a=d[FRESH]
        b=d["11110"]
        self.assertEqual([q["before"] for q in a],[q["before"] for q in b])
        self.assertTrue(all(x["ask"]!=y["ask"] for x,y in zip(a,b)))
        for k,r in d.items():
            for i in range(0,192,4):
                change,discuss,imagine,unrelated=r[i:i+4]
                self.assertEqual(change["before"],unrelated["before"])
                self.assertNotEqual(change["ask"],unrelated["ask"])
                self.assertEqual(discuss["truth"],imagine["truth"])
                self.assertNotEqual(change["truth"],imagine["truth"])
        self.assertEqual(len(SITES),12)

    def test_stages(self):
        y=torch.zeros(6,4,N)
        y[1:,0,2]=1.
        vote=torch.zeros(6,4,WORDS,N)
        vote[:,0,0,2]=torch.tensor([.95,.50,.95,.95,.6,.98])
        vote[2,3,0,4]=.55
        keep=1.-vote.sum(-1,keepdim=True)
        read=torch.zeros(6,WORDS+1)
        read[:,0]=torch.tensor([1.,1.,1.,.61,.7,.92])
        read[:,1]=1.-read[:,0]
        s=trace(y,vote,keep,read)
        self.assertEqual(s[:,0].tolist(),[0,1,2,3,4,5])
        self.assertAlmostEqual(float(s[2,2]),.95*.45,places=6)
        self.assertAlmostEqual(float(s[-1,5]),.98*.92,places=6)

    def test_location_moves(self):
        g=torch.Generator().manual_seed(75893)
        y=torch.zeros(20,4,N)
        y[:,1,7]=1.
        vote=(torch.rand(20,4,WORDS,N+1,generator=g)*20).softmax(-1)
        v,keep=vote[:,:,:,:-1],vote[:,:,:,-1:]
        read=(torch.rand(20,WORDS+1,generator=g)*9.).softmax(-1)
        a=trace(y,v,keep,read)
        seq=[3,1,2,0]
        b=trace(y,v[:,:,seq],keep[:,:,seq],read[:,seq+[4]])
        torch.testing.assert_close(a,b)
        self.assertTrue((a[:,5]>0).all())


if __name__=="__main__":
    unittest.main()
