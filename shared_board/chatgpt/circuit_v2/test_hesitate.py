import unittest
import torch
from wholeword_cell import signs
from hesitate_cell import Compass,Signal,currents,METER,WIDTH
from hesitate_fit import LOCK,order,learn,new,optimizer
from hesitate_cases import freeze
from hesitate_tape import batches


class Calibration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(157)
        torch.set_num_threads(1)

    def test_layout(self):
        train,held,key=freeze()
        self.assertEqual(len(held),24)
        self.assertEqual(len(train),192)
        self.assertEqual(key,LOCK)

    def test_charge(self):
        bank=signs()
        fields=torch.zeros(3,12,16)
        fields[:,0]=bank[241]
        fields[:,1]=bank[3]
        fields[1,2:]=bank[505]
        fields[2,0]=0.
        start=fields.clone()
        stat=currents(fields,bank,torch.ones(4096,dtype=torch.bool))
        self.assertTrue(torch.equal(start,fields))
        self.assertEqual(stat.shape,(3,METER))
        # At finite voltage, position 1 is a probable stop. Quantify
        # the remaining tail rather than assuming probability exactly 1.
        self.assertGreater(float(stat[1,0]),float(stat[0,0]))
        remain=1.-(4.*bank[3]@bank.T).softmax(0)[3]
        self.assertGreater(float(remain),0.)
        self.assertLessEqual(float((stat[1]-stat[0]).abs().max()),12*float(remain))
        saturated=fields.clone()
        saturated[:,1]*=3.
        hard=currents(saturated,bank,torch.ones(4096,dtype=torch.bool))
        self.assertTrue(torch.equal(hard[0],hard[1]))
        self.assertGreater(stat[0,0],stat[2,0])
        self.assertTrue(torch.isfinite(stat).all())

    def test_pairing(self):
        flags=torch.tensor([[0,0],[0,1],[0,1],[0,0],[-1,-1]])
        pair,mix=batches(flags,["q","q","p","p","control"],2)
        self.assertTrue(torch.equal(pair,torch.tensor([[3,2],[0,1]])))
        self.assertEqual(mix.tolist(),[1,0,3,2,4])

    def test_split(self):
        menu=torch.randn(45,4).softmax(1)
        a=Signal(menu,torch.randn(45,WIDTH),torch.rand(45,METER))
        m=new(2,"active")
        self.assertTrue(torch.equal(menu,m(a)[0]))
        opt=optimizer(m)
        y=torch.tensor([[0,k%2] if k<30 else [-1,-1] for k in range(45)])
        z,_=batches(y,["q"]*30+["k"]*15,2)
        for n,r in enumerate(order(2,len(menu),z)[:3]):
            learn(m,opt,(a,y),r,n+1)
        mixed=m(a)[0]
        self.assertTrue(torch.equal(menu[:,::2],mixed[:,::2]))
        self.assertTrue((mixed>=0).all())
        torch.testing.assert_close(mixed.sum(1),torch.ones(45))
