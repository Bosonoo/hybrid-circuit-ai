"""SLATE electrical and optical boundary checks. No external data."""
import io
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from book_cell import count,make
from book_slate import transplant


CASES=("silt","reed","slate")


def pieces():
    # A user message, navigation, an observed note, reply, and new turn.
    return torch.tensor([[0,1,104,201,3,2,4,7,303,401,7,501,3,1,88,3,2,4,7,7,83,3],
                         [0,1,15,3,2,7,302,333,7,4,7,17,18,7,111,3,0,1,90,3,2,3]])


def flatten(s):
    return torch.cat([t.reshape(len(t),-1) for layer in s for t in layer],1)


class SlateTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(413)

    @torch.no_grad()
    def test_neutral(self):
        parent=make("rail",fast=False)
        x=pieces()
        y=parent(x)[0]
        shape=set()
        for kind in CASES:
            net=make(kind,fast=False)
            transplant(net,parent)
            z,s=net.practice(x+(x.eq(2).long()<<12),None)
            self.assertTrue(torch.equal(y,z))
            shape.add((count(net),flatten(s).size(1)))
        self.assertEqual(len(shape),1)

    def test_observation_and_turn(self):
        x=pieces()
        for k in CASES:
            net=make(k,fast=False)
            mask=net.eligible(x,torch.zeros(2,1))
            self.assertEqual(x[0][mask[0]].tolist(),
                [104,201,88] if k=="reed" else [104,201,303,401,88])
            self.assertEqual(x[1][mask[1]].tolist(),
                [15,90] if k=="reed" else [15,302,333,17,18,90])
            # One tick in the middle of a page with no opening delimiter.
            self.assertEqual(net.eligible(x[:1,8:10],torch.tensor([[-2.]])).all().item(),k!="reed")

    @torch.no_grad()
    def test_serial(self):
        x=pieces()
        for k in CASES:
            net=make(k,fast=False)
            for l in (net.couple,net.returning,net.lamps,net.intensity,net.spread):
                l.weight.normal_(0.,.03)
            x1=x+((x==2).long()<<12)+((x==4).long()<<13)
            y,last=net.practice(x1,None)
            serial=None
            frames=[]
            for p in x1.split(1,1):
                v,serial=net.practice(p,serial)
                frames.append(v)
            torch.testing.assert_close(torch.cat(frames,1),y,rtol=2.e-4,atol=3.e-5)
            torch.testing.assert_close(flatten(serial),flatten(last),rtol=2.e-4,atol=3.e-5)
            _,mid=net.practice(x1[:,:9],None)
            recorded=io.BytesIO()
            torch.save(mid,recorded)
            recorded.seek(0)
            res=torch.load(recorded,weights_only=True)
            u,done=net.practice(x1[:,9:],mid)
            v,new=net.practice(x1[:,9:],res)
            self.assertTrue(torch.equal(v,u) and torch.equal(flatten(done),flatten(new)))

    @torch.no_grad()
    def test_write_intervention(self):
        a=pieces()[:1,:13]
        b=a.clone()
        b[0,8]=902
        for k in CASES:
            net=make(k,fast=False)
            _,after=net(a)
            _,changed=net(b)
            self.assertEqual(torch.equal(after[-1][0],changed[-1][0]),k=="reed")
            # Every condition can see arriving light in its normal cascade.
            self.assertFalse(torch.equal(after[0][0],changed[0][0]))
            # Changing the note cannot change an earlier command.
            self.assertTrue(torch.equal(net(a)[0][:,:8],net(b)[0][:,:8]))

    def test_gradients(self):
        for k in CASES:
            net=make(k,fast=False)
            stream=pieces()
            x=stream+((stream==2).long()<<12)
            out,_=net.practice(x,None)
            out[:,:,9].sum().backward()
            for l in (net.lamps,net.spread,net.intensity,net.couple):
                self.assertGreater(l.weight.grad.abs().sum().item(),0.)


if __name__=="__main__":
    unittest.main()
