import unittest
import torch
from book_cell import Rail
from book_residual import Residual
from quarterss_train import Candidate,ROUTES,train_batch,exact


class Updates(unittest.TestCase):
    def test_parts(self):
        torch.manual_seed(427)
        torch.set_num_threads(1)
        nets={k:Candidate(net,k) for k,net in zip(ROUTES,[Rail("small",False),Residual("small")])}
        old={k:[p.detach().clone() for p in v.net.parameters()] for k,v in nets.items()}
        opts={k:torch.optim.AdamW(t.bank.parameters(),lr=.0015,weight_decay=.02,foreach=False)
              for k,t in nets.items()}
        x=torch.tensor([[0,1,7,3,2,35,36,0],[0,1,16,18,3,2,19,20]])
        y=torch.tensor([[1,7,3,2,35,36,3,0],[1,16,18,3,2,19,20,3]])
        batch=(x,y,x.eq(2)|(x>=19))
        good=exact(nets,batch)
        for k in ROUTES:
            self.assertGreater(good[k]["grad"],0.)
            net=nets[k].net
            a,_=net(x)
            b,_=net(x[:,:6])
            self.assertLess(float((a[:,:6]-b).abs().max().detach()),2.e-5)
        for step in range(1,4):
            train_batch(nets,opts,batch,step)
        for k,row in nets.items():
            self.assertTrue(row.unchanged())
            changed=0
            for p,o in zip(row.net.parameters(),old[k]):
                if not torch.equal(p,o):
                    self.assertIs(p,row.bank[0])
                    changed+=1
                    active=0
                    for idx,part in enumerate((p-o).chunk(3)):
                        any_change=(part!=0).any().item()
                        self.assertEqual(any_change,idx==row.target)
                        active+=int(any_change)
                    self.assertEqual(active,1)
            self.assertEqual(changed,1)

if __name__=="__main__":
    unittest.main()
