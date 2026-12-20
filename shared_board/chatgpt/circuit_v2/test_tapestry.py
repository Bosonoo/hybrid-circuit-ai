"""TAPESTRY assignment objective tests."""
import itertools
import unittest
import torch
from tapestry_train import (events,either,PLACEMENTS,objective,write_sequence,N,WORDS,TURN,
                             C,P,H,B,BATCH,WIDTH,Binder,patches)


class Assignment(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23523)
        torch.set_num_threads(1)
        self.a=torch.randn(5,TURN,WORDS,N+1).softmax(-1).requires_grad_(True)
        self.r=torch.randn(5,WORDS+1).softmax(-1).requires_grad_(True)
        pos=torch.full((5,TURN,WORDS),N)
        pos[:,0,:3]=torch.tensor([17,8,38])
        pos[:,1,1]=4
        self.pos=pos
        self.q=torch.arange(5)%3

    def test_exhaustive(self):
        ll=events(self.a,self.r,self.pos,self.q)
        self.assertTrue((ll.logsumexp(1)<0).all())
        for j,p in enumerate(PLACEMENTS):
            ref=self.r[0,p[self.q[0]]].log()
            for i,r in itertools.product(range(TURN),range(WORDS)):
                ref=ref+self.a[0,i,p[r],self.pos[0,i,r]].log()
            torch.testing.assert_close(ll[0,j],ref)
        self.assertTrue(either(ll,False)<either(ll,True))

    def test_no_fixed_order(self):
        a,r=self.a,self.r
        ll=events(a,r,self.pos,self.q)
        new=events(a[:,:,[2,0,3,1]],r[:,[2,0,3,1,4]],self.pos,self.q)
        torch.testing.assert_close(ll.sort(1).values,new.sort(1).values)
        self.assertNotEqual(float(ll[:,0].mean().detach()),float(new[:,0].mean().detach()))
        for option in (False,True):
            p,q=torch.autograd.grad(either(ll,option),(a,r),retain_graph=True)
            self.assertTrue(torch.isfinite(p).all() and torch.isfinite(q).all())
            self.assertGreater(p.abs().sum(),0)
            self.assertGreater(q.abs().sum(),0)

    def test_identity_and_wrong_label(self):
        m=Binder("single")
        other=Binder("shown")
        other.load_state_dict(m.state_dict())
        board=torch.randn(B*TURN,N,WIDTH)
        board[:,:,2*H:2*H+2]=1.
        z=torch.randn(B*TURN,H)
        code=torch.sign(torch.randn(4096,C))
        feat=board,z,patches(board,code[3])
        x=write_sequence(m,feat,B)
        y=write_sequence(other,feat,B)
        self.assertTrue(all(torch.equal(i,j) for i,j in zip(x,y)))
        target=torch.randint(8,4096,(B,P))
        target[BATCH:]=0
        keys=torch.arange(BATCH)%3
        labels=self.pos[0].repeat(BATCH,1,1)
        common=feat,torch.zeros(B,TURN,N),target,code
        loss=objective(m,(*common,labels,keys))[0]
        # A relabelling of the three latent rows leaves the untrained
        # anonymous loss unchanged. Corrupt the observed positions instead.
        symmetric=objective(m,(*common,labels.roll(1,dims=2),keys))[0]
        torch.testing.assert_close(loss,symmetric)
        wrong=labels.clone()
        wrong[:,0,0]=2
        alt=objective(m,(*common,wrong,keys))[0]
        self.assertTrue(torch.isfinite(loss))
        self.assertNotEqual(loss.detach(),alt.detach())
        loss.backward()
        for p in m.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue(all(torch.equal(i,j) for i,j in zip(x,write_sequence(m,feat,B))))


if __name__=="__main__":
    unittest.main()
