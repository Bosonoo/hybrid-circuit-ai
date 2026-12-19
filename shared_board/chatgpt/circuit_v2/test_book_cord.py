"""Control for CORD as a change in gradient horizon only."""
import unittest
import torch

import book_cord as c
import book_stream
from book_cell import make,detached


class CreditTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(431811)
        self.lanes=c.groups("cpu")
        self.net=make("cadenza",fast=False)
        # Also test a live branch whose new taps are no longer zero.
        with torch.no_grad():
            for m in (self.net.couple,self.net.returning):
                m.weight.normal_(0,.04)

    def test_streams(self):
        deck=object.__new__(book_stream.Edition)
        deck.device="cpu"
        deck.series=[]
        start=0
        for n in (5,6,5):
            deck.series.append((torch.arange(40061)+start*100,torch.arange(n)[:,None]*43))
            start+=n
        self.assertEqual(sorted(self.lanes.flatten().tolist()),list(range(16)))
        for lap in range(2):
            assembled,masks=deck.brief_batch(lap,c.LENGTH)
            for section in range(4):
                xs,tags,idx=c.schedule(deck,self.lanes,4*lap+section)
                self.assertTrue(torch.equal(assembled[idx],xs))
                self.assertTrue(torch.equal(masks[idx],tags))
                self.assertTrue((idx<5).any() and (idx>=11).any() and ((idx>=5)&(idx<11)).any())
                for k in range(8):
                    obs,early=deck.brief_batch(lap*8+k,c.BLOCK)
                    self.assertTrue(torch.equal(xs[:,k*256:k*256+257],obs[idx]))
                    self.assertTrue(torch.equal(tags[:,k*256:k*256+256],early[idx]))

    def test_delayed_credit(self):
        lane=self.lanes[0]
        net=self.net
        active=net.initial(16)
        def probe(kind,reset=15):
            net.zero_grad(set_to_none=True)
            x=torch.tensor([[0,1,77,41,3,2,reset,63,45,158,181,88]]*4)
            y,after=c.train(net,x,active,lane,kind,4)
            y[:,-1,951].sum().backward()
            self.assertTrue(all(not v.requires_grad for layer in after for v in layer))
            return y.detach(),after,net.embedding.weight.grad[77].norm().item()
        a,x,g=probe("short")
        b,y,h=probe("through")
        self.assertEqual(g,0.)
        self.assertGreater(h,1.e-8)
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(all(torch.equal(u,v) for left,right in zip(x,y,strict=True)
                            for u,v in zip(left,right,strict=True)))
        self.assertEqual(probe("through",0)[2],0.)

    def test_gradient_matches_whole(self):
        idx=self.lanes[-1]
        xs=torch.randint(9,2048,(4,24))
        xs[:,0]=1
        xs[:,8:10]=torch.tensor([3,2])
        vals=self.net.initial(16)
        a,live=c.train(self.net,xs,vals,idx,"through",8)
        (a[:,-1,27]**2).mean().backward()
        grad=self.net.embedding.weight.grad.clone()
        self.net.zero_grad(set_to_none=True)
        b,state=self.net(xs,c.gather(vals,idx))
        (b[:,-1,27]**2).mean().backward()
        torch.testing.assert_close(a,b,atol=1.e-4,rtol=.001)
        torch.testing.assert_close(grad,self.net.embedding.weight.grad,atol=.0001,rtol=.001)
        for j,(orig,later) in enumerate(zip(vals,live,strict=True)):
            for k,(u,v) in enumerate(zip(orig,later,strict=True)):
                self.assertTrue(torch.equal(u[self.lanes[0]],v[self.lanes[0]]))
                torch.testing.assert_close(v[idx],state[j][k],atol=.0001,rtol=.001)

    def test_state_restart(self):
        prev=self.net.initial(16)
        for i in range(9):
            row=self.lanes[i%4]
            x=torch.randint(8,128,(4,8))
            if i==4:
                saved=tuple(tuple(v.clone() for v in s) for s in prev)
            out,prev=c.train(self.net,x,prev,row,"through",block=4)
            if i>=4:
                copy,saved=c.train(self.net,x,saved,row,"short",block=4)
                self.assertTrue(torch.equal(out,copy))
        with self.assertRaises(ValueError):
            c.train(self.net,x,prev,row,"short",block=7)
