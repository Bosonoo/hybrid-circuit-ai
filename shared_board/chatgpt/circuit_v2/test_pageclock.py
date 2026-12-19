"""Check time and phase currents through an optical visit."""
import unittest
import torch
from test_book_slate import pieces,flatten
from book_cell import make,count
from pageclock_audit import labels


class PageClock(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(254)
        self.old=make("slate",fast=False)
        self.net=make("quartz",fast=False)
        with torch.no_grad():
            self.old.returning.weight.normal_(std=.01)
        self.net.load_state_dict(self.old.state_dict())
        self.x=pieces()
        self.volts=torch.randn(*self.x.shape,self.net.d)

    def test_unobserved_text(self):
        body=self.x.masked_fill((self.x>3)&(self.x<8),80)
        states=self.old.initial(len(body))[-2]
        a,s=self.old.response(body,self.volts,states)
        b,t=self.net.response(body,self.volts,states)
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(s,t,strict=True)))
        self.assertEqual(count(self.old),count(self.net))
        self.assertEqual(flatten(self.old.initial(1)).size(),flatten(self.net.initial(1)).size())

    def test_render_read_write_and_reset(self):
        data=torch.tensor([[0,1,33,3,2,4,5,7,43,25,7,700,701,6,7,405,7,3]])
        old,now=(net.initial(1)[-2] for net in (self.old,self.net))
        saved=None
        for i in range(data.size(1)):
            k=data[:,i:i+1]
            _,old=self.old.response(k,self.volts[:1,i:i+1],old)
            _,now=self.net.response(k,self.volts[:1,i:i+1],now)
            if i==4:
                saved=now[0].detach().clone()
                self.assertGreater(saved.norm(),.01)
            if 5<=i<=16:
                self.assertTrue(torch.equal(saved,now[0]))
                self.assertEqual(old[0].norm(),0.)
                elapsed=min(2,max(0,i-10))
                torch.testing.assert_close(now[1][0],1-self.net.retention**elapsed,atol=1.e-6,rtol=0.)
        self.assertTrue(all(t.norm()==0 for t in now))

    def test_batch_forward_and_splits(self):
        with torch.no_grad():
            expected,final=self.net(self.x)
            for cut in (1,6,8,10,17):
                a,s=self.net(self.x[:,:cut])
                b,t=self.net(self.x[:,cut:],s)
                torch.testing.assert_close(flatten(final),flatten(t),rtol=1.e-4,atol=1.e-5)
                torch.testing.assert_close(expected,torch.cat((a,b),1),rtol=1.e-4,atol=1.e-5)

    def test_gradient_of_prior_plan(self):
        data=self.volts.clone().requires_grad_()
        out,_=self.net.response(self.x,data,self.net.initial(2)[-2])
        out[0,11].square().mean().backward()
        self.assertGreater(data.grad[0,5].abs().sum(),0.)
        self.assertEqual(data.grad[0,6:11].abs().sum(),0.)
        self.assertEqual(data.grad[0,12:].abs().sum(),0.)
        self.assertTrue(torch.isfinite(data.grad).all())

    def test_scalar_guard(self):
        active,n,control,light=labels(self.x).unbind(-1)
        self.assertEqual(n[0,10:13].tolist(),[0,1,0])
        self.assertEqual(light[0,6:11].tolist(),[0,0,1,1,0])
        self.assertEqual(control[0,6:11].tolist(),[1,1,0,0,1])
        self.assertEqual(active[0,10:13].tolist(),[1,1,0])
