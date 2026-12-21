import unittest
import torch
from inset_cases import material,lock,schedule,signature,COUNT
from inset_cell import Inset,Pins,Reading,ascii_light,sheets,DIGITS,ROWS,FEATURE,practice_loss
from inset_fit import HASH,make
from inset_body import Writing


class Fake:
    def encode(self,raw):
        return (raw+8).tolist()


class Probe(unittest.TestCase):
    def test_lock(self):
        self.assertEqual(signature(lock()),HASH)
        a,b=material()
        for seed in (1,2,3):
            self.assertEqual(torch.bincount(torch.tensor(schedule(seed))).tolist(),[12]*COUNT)
        self.assertFalse({x["name"] for x in a}&{r[side]["name"] for r in b for side in ("left","right")})

    def test_pins(self):
        p=Pins(torch.randn(4096,64),Fake())
        x=p.encode(ascii_light("Al took a clock."))
        self.assertEqual(x.pieces[0,:4].tolist(),[41,84,3,0])
        self.assertEqual(x.x[:,-1].sum(),4.)
        self.assertEqual(x.x.size(),(32,FEATURE))
        self.assertEqual(x.x[3,-6],1.)
        self.assertEqual(p.encode(ascii_light("go "*40)).x[:,-1].sum(),32.)

    def test_output(self):
        net=make(1)
        torch.manual_seed(5)
        x=torch.randn(5,ROWS,FEATURE)
        x[:,:,-1]=1.
        y=torch.randint(8,4096,(5,ROWS,DIGITS))
        q=torch.randn_like(x)
        q[:,:,-1]=1.
        z=net(x,y,q)
        ordinary=torch.randn(5,4096)
        self.assertTrue(torch.equal(net.combine(ordinary,net.currents(z),0),ordinary))
        labels=y[:,0,:].clone()
        labels[1]=0
        release=torch.tensor([1.,0.,0.,1.,0.])
        loss,_=practice_loss(net,z,labels,release)
        loss.backward()
        for k,j in net.named_parameters():
            self.assertGreater(j.grad.norm(),0.,k)
        self.assertEqual(net.deposit(x,y).shape,(5,32,192))

    def test_no_crossing(self):
        net=make(2)
        p=Pins(torch.randn(4096,64),Fake())
        x=sheets([p.encode(ascii_light(s)) for s in ("","Two friends were there.")])
        z=net(*x,x.x)
        self.assertEqual(z.level[0],0.)
        self.assertGreater(z.level[1],0.)
        self.assertTrue(torch.equal(z.value[0],torch.zeros_like(z.value[0])))
        self.assertFalse(z.evidence[1,4:].any())
        old=z.evidence[1].detach().clone()
        x.x[0].fill_(1.)
        x.pieces[0].fill_(10)
        self.assertTrue(torch.equal(net(*x,x.x).evidence[1],old))

    def test_release(self):
        net=Inset()
        values=torch.zeros(2,DIGITS,16)
        values[:,:2]=net.alphabet[torch.tensor([333,3])]
        field=Reading(values,None,torch.tensor([40.,40.]),torch.tensor([40.,-40.]),torch.ones(2))
        v,w=net.currents(field)
        self.assertGreater(w[1,1],.99)
        self.assertLess(w[0,1],.0001)
        self.assertEqual(v[:,0].argmax(-1).tolist(),[333,333])

    def test_sequence(self):
        class Frozen:
            def decode(self,z):
                return ""
            def net(self,ids,s):
                return torch.zeros((len(ids),1,4096)),s
        net=make(3)
        body=Writing(Frozen(),None,None,net)
        ids=torch.tensor([[50,82,3],[77,3,0]])
        words=torch.zeros(2,DIGITS,16)
        words[:,:3]=net.alphabet[ids]*ids.ne(0).unsqueeze(-1)
        bank=net.initial(2).flatten(1)
        clear=torch.tensor([[40.],[40.]])
        s=((bank,words.flatten(1),clear,-clear,torch.ones(2,1)),)
        y,s=body.net(ids[:,0:1],s)
        self.assertEqual(y[:,0].argmax(-1).tolist(),[82,3])
        y,s=body.net(ids[:,1:2],s)
        self.assertEqual(int(y[0,0].argmax()),3)
        self.assertTrue(torch.equal(y[1],torch.zeros_like(y[1])))
        y,s=body.net(torch.tensor([[3],[3]]),s)
        self.assertFalse(y.any())
