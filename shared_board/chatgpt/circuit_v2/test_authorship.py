"""Local AUTHORSHIP checks. Random networks and synthetic choices only."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from authorship_cell import Authorship,mute,exchange,Trace
from authorship_cases import test,examples,COURSES,STEPS,lock
from authorship_fit import parent,checksum,SEAL,count
from longview_cell import Longview
from book_cell import Rail

torch.set_num_threads(1)


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27933)
        self.x=torch.tensor([[0,1,9,15,3,2,16,10,3,1,90,102,3,2],
                             [0,1,9,15,3,2,25,94,3,1,90,102,3,2]])

    def test_deck(self):
        self.assertEqual(lock(),SEAL)
        for seed in (1,2,3):
            for j in range(STEPS):
                (m,n),meta=examples(seed,j,j%4)
                self.assertEqual([s for s,_ in m],[s for s,_ in n])
                self.assertNotEqual(m[0][1],n[0][1])
                self.assertNotEqual(m[-1][1],n[-1][1])
                self.assertNotEqual(set(meta[2:4]),set(test.COLOURS))
                self.assertNotEqual(set(meta[6:8]),set(test.PLACES))
                for d in (m,n):
                    initial=d[0][1]
                    _,sw,a,b,c,other,p,q,_,_=meta
                    now=(b if initial==a else a) if sw else initial
                    target=(initial,now,p if now==c else q)[meta[0]]
                    self.assertEqual(d[-1][1],target)

    def test_causality(self):
        for k in COURSES:
            body=Longview(Rail("small",False),"fade",False)
            model=Authorship(body,k)
            prior,s=body(self.x)
            new,v=model(self.x)
            self.assertTrue(torch.equal(new,prior))
            self.assertTrue(all(torch.equal(x,y) for a,b in zip(s,v[:-1],strict=True)
                                for x,y in zip(a,b,strict=True)))
            self.assertEqual(count(model),2*(256*256+49664))
            self.assertEqual(torch.equal(v[-1][0][0],v[-1][0][1]),k=="owner")
            self.assertEqual(sum(q.numel() for q in v[-1]),2*257)
            with torch.no_grad():
                model.trace.send.weight.normal_(0.,.01)
                y,new=model(self.x)
                self.assertTrue(torch.equal(y[0,:6],y[1,:6]))
                state=None
                out=[]
                for t in (self.x[:,:7],self.x[:,7:9],self.x[:,9:]):
                    z,state=model(t,state)
                    out.append(z)
                torch.testing.assert_close(y,torch.cat(out,1),rtol=1.e-4,atol=2.e-5)
                for p,q in zip(new[-1],state[-1],strict=True):
                    torch.testing.assert_close(p,q,rtol=1.e-5,atol=1.e-5)
                _,reset=model(self.x[:,:1],state)
                self.assertFalse(reset[-1][0].count_nonzero())
                self.assertFalse(reset[-1][2].count_nonzero())
                self.assertFalse(mute(state)[-1][0].count_nonzero())
                self.assertTrue(torch.equal(exchange(state,reset)[-1][0],reset[-1][0]))
                self.assertTrue(exchange(state,reset)[-1][1] is state[-1][1])

    def test_hold_and_isolate(self):
        for k in COURSES:
            tr=Trace(64,k,False)
            x=torch.randn(2,self.x.shape[1],64)
            _,start=tr(x[:,:6],self.x[:,:6],tr.initial(2))
            _,wrote=tr(x[:,6:9],self.x[:,6:9],start)
            _,end=tr(x[:,9:],self.x[:,9:],wrote)
            self.assertEqual(torch.equal(start[0],wrote[0]),k=="owner")
            self.assertEqual(torch.equal(wrote[0],end[0]),k=="writer")
            self.assertTrue(end[0].abs().max()<=1.)

    def test_gradient_and_delta(self):
        for a in ("barebriefbase","bareequalres"):
            for k in COURSES:
                torch.manual_seed(1234)
                model=Authorship(parent.network(a,False),k)
                link=model.trace
                before=checksum(model.base)
                optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
                for step in (1,2):
                    optim.zero_grad(set_to_none=True)
                    y,_=model(self.x)
                    y[:,-1,14].sum().backward()
                    self.assertTrue(link.send.weight.grad.norm()>0.)
                    self.assertEqual(bool(link.contacts.weight.grad.norm()>0.),step==2)
                    optim.step()
                self.assertEqual(checksum(model.base),before)
                delta=model.delta()
                self.assertFalse(any(s.startswith("base.") for s in delta))
                torch.manual_seed(1234)
                copy=Authorship(parent.network(a,False),k).load_delta(delta)
                self.assertEqual(checksum(copy),checksum(model))
                self.assertTrue(torch.equal(copy(self.x)[0],model(self.x)[0]))


if __name__=="__main__":
    unittest.main()
