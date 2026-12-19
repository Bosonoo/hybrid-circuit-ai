"""Pin is an initially neutral intervention on the very same cascade."""
import unittest
import torch
from book_cell import make,count,detached
from book_pin import transplant


class PinCases(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(55)
        torch.set_num_threads(1)
        self.model=make("pin","small",False)
        self.msg=torch.tensor([[0,1,100,102,103,3,2,211],[0,1,98,345,42,3,2,323]])

    def test_neutral_and_typed(self):
        rail=make("rail","small",False)
        transplant(self.model,rail)
        with torch.no_grad():
            x,before=rail(self.msg)
            y,after=self.model(self.msg)
            self.assertTrue(torch.equal(x,y))
            for a,b in zip(before,after[:-1],strict=True):
                for u,v in zip(a,b,strict=True):
                    self.assertTrue(torch.equal(u,v))
            self.assertEqual(after[-1][0].shape,(2,6144))
            self.assertGreater(after[-1][0].abs().sum().item(),0)
            self.assertLessEqual(after[-1][0].abs().max().item(),1.)
            self.assertEqual(count(self.model)-count(rail),50*256+24)
            self.assertEqual(count(self.model),count(make("mute","small",False)))
        self.assertRaises(ValueError,transplant,self.model,self.model)
        self.model.enable.weight.data.add_(.012)
        self.assertRaises(ValueError,transplant,self.model,rail)

    def test_no_future_continuous_boundary(self):
        net=self.model
        with torch.no_grad():
            net.enable.weight.normal_(std=.02)
            y,state=net(self.msg)
            a,sa=net(self.msg[:,:3])
            b,sb=net(self.msg[:,3:],sa)
            torch.testing.assert_close(torch.cat([a,b],1),y,atol=3.e-5,rtol=2.e-5)
            torch.testing.assert_close(sb,state,atol=3.e-5,rtol=2.e-5)
            z,sz=net(self.msg,state)
            self.assertTrue(torch.equal(z,y))
            torch.testing.assert_close(state,sz,atol=0,rtol=0)
            other=make("mute","small",False)
            other.load_state_dict(net.state_dict())
            mute,sm=other(self.msg)
            self.assertTrue(torch.equal(mute[:,0],y[:,0]))
            self.assertFalse(torch.equal(mute[:,1:],y[:,1:]))
            self.assertTrue(torch.equal(sm[0][0],state[0][0]))

    def test_coupling_first_learning_later(self):
        net=self.model
        for j in range(2):
            net.zero_grad(set_to_none=True)
            y,st=net(self.msg)
            y[:,-1,100].sum().backward()
            self.assertTrue(torch.isfinite(y).all())
            self.assertGreater(net.enable.weight.grad.norm().item(),0)
            for v in [net.program.weight,net.address.weight,net.shift,net.phase]:
                self.assertTrue(torch.isfinite(v.grad).all())
                self.assertEqual(v.grad.abs().max().item()>0,j>0)
            with torch.no_grad():
                net.enable.weight.add_(-.0002*net.enable.weight.grad)
            self.assertFalse(detached(st)[-1][0].requires_grad)
