from unittest import TestCase
import torch
from consult_fit import model,config,SEAL,sig,cases,COUNT,advance,optimizer,order,BATCH
from consult_cell import strength,mixed,STEPS,CHANNELS,SIZE
from notepad_cell import DeskRegion,wrap,split


class Choice(TestCase):
    def test_identity(self):
        net=model(1)
        x=torch.randn(100,SIZE)
        y=torch.randn(100,4)
        expected=torch.arange(100)%4
        assert torch.equal(net(x,y),y)
        ids=order(1,100)
        opt=optimizer(net)
        a=advance(net,opt,y,x,expected,ids[0],1)
        b=advance(net,opt,y,x,expected,ids[1],2)
        self.assertEqual(a["gradient"]["direction.weight"],0)
        self.assertGreater(b["gradient"]["direction.weight"],0)
        self.assertLessEqual(float((net(x,y)-y).detach().abs().max()),24.)

    def test_lock(self):
        practice,held,old,receipt=cases()
        self.assertEqual((len(practice),len(held),len(old)),(COUNT,24,24))
        self.assertEqual(sig(receipt),SEAL)
        self.assertEqual(len({r["origin"] for r in practice+held}),COUNT+24)
        self.assertEqual(len({r["query"] for r in held}),6)

    def test_contents(self):
        a=DeskRegion().rest(1)
        b=a._replace(bank=torch.ones_like(a.bank))
        x=wrap((),a)
        y=wrap((),b)
        for kind,ratio in (("shared",.75),("half",.5)):
            _,v=split(mixed(x,kind,y))
            self.assertTrue(torch.all(v.bank==ratio))
            self.assertTrue(torch.equal(v.recent,a.recent))
        u=torch.randn(2,STEPS,CHANNELS)
        self.assertTrue(torch.equal(strength(u),strength(-u)))
        self.assertEqual(strength(u).shape,(2,STEPS))
